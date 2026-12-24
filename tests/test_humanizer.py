from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.main import app

client = TestClient(app)

SAMPLE_TEXT = (
    "In today's fast-paced world, it is important to note that teams utilize automation. "
    "Furthermore, they do not always delve into why a workflow cannot scale."
)
LONG_TEXT = " ".join([SAMPLE_TEXT] * 4)  # long enough (100 words) to be refined
REWRITE = "Teams use automation a lot. They don't always stop to ask why a workflow won't scale."


def _settings(key: str):
    return type(
        "S",
        (),
        {
            "deepseek_api_key": SecretStr(key),
            "deepseek_base_url": "https://api.deepseek.com",
            "deepseek_model": "deepseek-chat",
        },
    )()


def _deepseek_response(status: int = 200, content: str = REWRITE, finish_reason: str = "stop", tokens=(100, 40)):
    resp = MagicMock()
    resp.status_code = status
    resp.json = lambda: {
        "choices": [{"message": {"content": content}, "finish_reason": finish_reason}],
        "usage": {"prompt_tokens": tokens[0], "completion_tokens": tokens[1], "total_tokens": sum(tokens)},
    }
    return resp


@pytest.fixture
def server_key(monkeypatch):
    monkeypatch.setattr("app.services.humanizer.get_settings", lambda: _settings("sk-server-only-key-12345"))


def test_capabilities_reports_detector_state_and_features(monkeypatch):
    monkeypatch.setattr("app.services.humanizer.get_settings", lambda: _settings(""))
    body = client.get("/api/capabilities").json()
    assert set(body) == {"detector", "humanizer", "web_search"}
    assert body["detector"] == "ready"
    assert body["humanizer"] is False
    assert isinstance(body["web_search"], bool)


def test_humanize_without_server_key_returns_503(monkeypatch):
    monkeypatch.setattr("app.services.humanizer.get_settings", lambda: _settings(""))
    response = client.post("/api/humanize", json={"text": SAMPLE_TEXT})
    assert response.status_code == 503
    assert "isn't enabled" in response.json()["detail"]


def test_humanize_uses_server_key_only_and_rechecks_both_texts(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Teams use": 0.25}
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_deepseek_response())) as mock_post:
        response = client.post(
            "/api/humanize",
            headers={"X-API-Key": "sk-attacker-injected-key"},
            json={"text": SAMPLE_TEXT, "tone": "casual", "strength": "strong"},
        )
    assert response.status_code == 200
    assert mock_post.await_count == 3  # one candidate per voice, no refinement needed at 20%
    for call in mock_post.call_args_list:
        kwargs = call.kwargs
        assert kwargs["headers"]["Authorization"] == "Bearer sk-server-only-key-12345"
        assert kwargs["json"]["temperature"] == 1.1
        assert kwargs["json"]["messages"][1]["content"] == SAMPLE_TEXT
        assert "relaxed and conversational" in kwargs["json"]["messages"][0]["content"]
    voices = {c.kwargs["json"]["messages"][0]["content"] for c in mock_post.call_args_list}
    assert len(voices) == 3

    data = response.json()
    assert data["humanized_text"] == REWRITE
    assert data["before_check"]["overall_score"] == 90.0
    assert data["after_check"]["overall_score"] == 25.0
    assert any("casual tone at strong strength" in n for n in data["notes"])
    assert not any("deepseek" in n.lower() for n in data["notes"])


def test_truncated_rewrite_adds_note(server_key):
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_deepseek_response(finish_reason="length"))):
        data = client.post("/api/humanize", json={"text": SAMPLE_TEXT}).json()
    assert any("too long" in n for n in data["notes"])


@pytest.mark.parametrize(
    "status, expected",
    [(401, 502), (402, 503), (429, 429), (500, 502)],
)
def test_deepseek_errors_are_mapped(server_key, status, expected):
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_deepseek_response(status=status))):
        response = client.post("/api/humanize", json={"text": SAMPLE_TEXT})
    assert response.status_code == expected
    assert "sk-server" not in response.text


def test_empty_rewrite_is_an_error(server_key):
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_deepseek_response(content="   "))):
        response = client.post("/api/humanize", json={"text": SAMPLE_TEXT})
    assert response.status_code == 502


def _sequenced(*responses):
    return AsyncMock(side_effect=[r if not isinstance(r, str) else _deepseek_response(content=r) for r in responses])


def test_lowest_scoring_candidate_wins(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Spoken": 0.6, "Plain": 0.25, "Reflective": 0.5}
    mock = _sequenced("Spoken version here.", "Plain version here.", "Reflective version here.")
    with patch("httpx.AsyncClient.post", new=mock):
        data = client.post("/api/humanize", json={"text": SAMPLE_TEXT}).json()
    assert mock.await_count == 3
    assert data["humanized_text"] == "Plain version here."
    assert data["after_check"]["overall_score"] == 25.0
    assert any("'plain' voice kept" in n for n in data["notes"])


def test_choppy_candidate_loses_to_slightly_higher_readable_one(server_key, fake_detector):
    choppy = "Gravel lot. Old farm. A porch. Peas. We sat on the hood and ate in silence."
    smooth = "We pulled into a gravel lot at an old farmstead and sat on the hood eating in silence."
    fake_detector.by_marker = {"fast-paced": 0.9, "Gravel lot": 0.15, "We pulled": 0.25}
    mock = _sequenced(choppy, smooth, smooth)
    with patch("httpx.AsyncClient.post", new=mock):
        data = client.post("/api/humanize", json={"text": SAMPLE_TEXT}).json()
    assert data["humanized_text"] == smooth


def test_truncated_candidate_is_skipped_when_others_are_complete(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Cut off": 0.1, "Complete": 0.25}
    mock = _sequenced(_deepseek_response(content="Cut off text", finish_reason="length"), "Complete one.", "Complete two.")
    with patch("httpx.AsyncClient.post", new=mock):
        data = client.post("/api/humanize", json={"text": SAMPLE_TEXT}).json()
    assert data["humanized_text"].startswith("Complete")
    assert not any("too long" in n for n in data["notes"])


def test_one_failed_candidate_does_not_fail_the_request(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Good": 0.2}
    mock = _sequenced(_deepseek_response(status=500), "Good one.", "Good two.")
    with patch("httpx.AsyncClient.post", new=mock):
        response = client.post("/api/humanize", json={"text": SAMPLE_TEXT})
    assert response.status_code == 200
    assert response.json()["humanized_text"].startswith("Good")


def test_still_flagged_result_gets_targeted_refinement(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Candidate": 0.8, "Second": 0.85, "Refined": 0.25}
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.", "Second A.", "Second B.", "Second C.", "Refined text.")
    with patch("httpx.AsyncClient.post", new=mock):
        data = client.post("/api/humanize", json={"text": LONG_TEXT}).json()
    assert mock.await_count == 7  # 3 candidates + 3 from the second batch + 1 refinement
    refine_call = mock.call_args_list[6].kwargs["json"]["messages"][1]["content"]
    assert "DRAFT:" in refine_call and "FLAGGED PASSAGES" not in refine_call  # all flagged: no second copy
    assert "Candidate A." in refine_call  # refines the best draft, not the original
    assert data["humanized_text"] == "Refined text."
    assert data["after_check"]["overall_score"] == 25.0
    assert any("80% → 25%" in n for n in data["notes"])


def test_worse_refinement_never_replaces_better_draft(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Candidate": 0.5, "Second": 0.9, "Worse": 0.9}
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.", "Second A.", "Second B.", "Second C.", "Worse one.", "Worse two.")
    with patch("httpx.AsyncClient.post", new=mock):
        data = client.post("/api/humanize", json={"text": LONG_TEXT}).json()
    assert mock.await_count == 8  # 3 candidates + 3 second-batch + MAX_REFINEMENTS
    assert data["humanized_text"] == "Candidate A."


def test_refinement_failure_keeps_best_draft(server_key, fake_detector):
    fake_detector.prob = 0.8
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.", "Second A.", "Second B.", "Second C.", _deepseek_response(status=429))
    with patch("httpx.AsyncClient.post", new=mock):
        response = client.post("/api/humanize", json={"text": SAMPLE_TEXT})
    assert response.status_code == 200
    assert response.json()["humanized_text"].startswith("Candidate")


def test_choppiness_penalty():
    from app.services.humanizer import choppiness_penalty

    assert choppiness_penalty("One. Two. Three. Four words here now. Five.") > 50
    assert choppiness_penalty("This is a normal sentence of some length. So is this one, more or less. And here is a third one. Fine.") == 0.0
    assert choppiness_penalty("Short. Also short.") == 0.0  # too few sentences to judge


def test_token_usage_is_summed_over_every_call_and_recorded(server_key, fake_detector, monkeypatch):
    record = AsyncMock(return_value=True)
    monkeypatch.setattr("app.main.analytics_service.record_event", record)
    fake_detector.by_marker = {"fast-paced": 0.9, "Candidate": 0.8, "Second": 0.85, "Refined": 0.2}
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.", "Second A.", "Second B.", "Second C.", "Refined text.")
    with patch("httpx.AsyncClient.post", new=mock):
        assert client.post("/api/humanize", json={"text": LONG_TEXT}).status_code == 200
    kwargs = record.await_args.kwargs
    assert kwargs["tokens_in"] == 700   # 7 calls x 100 prompt tokens
    assert kwargs["tokens_out"] == 280  # 7 calls x 40 completion tokens
    assert kwargs["api_calls"] == 7


# --- speed: early accept, overlap -------------------------------------------------------------


def test_clearly_good_candidate_is_accepted_without_waiting_for_the_others(server_key, fake_detector):
    """The first voice finishes quickly and scores well under 20%; the slow ones are cancelled."""
    import asyncio
    import time

    fake_detector.by_marker = {"fast-paced": 0.9, "Quick": 0.1, "Slow": 0.1}
    started_calls = []

    async def fake_post(self, url, json, headers):
        voice_prompt = json["messages"][0]["content"]
        started_calls.append(1)
        if "tell it the way" in voice_prompt:  # the "spoken" voice answers at once
            return _deepseek_response(content="Quick answer.", tokens=(100, 40))
        await asyncio.sleep(30)  # would time the test out if it were awaited
        return _deepseek_response(content="Slow answer.")

    t0 = time.monotonic()
    with patch("httpx.AsyncClient.post", new=fake_post):
        data = client.post("/api/humanize", json={"text": SAMPLE_TEXT}).json()
    assert time.monotonic() - t0 < 10
    assert len(started_calls) == 3  # all three were started in parallel...
    assert data["humanized_text"] == "Quick answer."  # ...but only the first was needed
    assert data["after_check"]["overall_score"] == 10.0
    assert any("1 version tried" in n for n in data["notes"])


def test_picked_event_says_how_many_versions_were_skipped(server_key, fake_detector):
    import asyncio
    import json

    fake_detector.by_marker = {"fast-paced": 0.9, "Quick": 0.1}

    async def fake_post(self, url, json, headers):
        if "tell it the way" in json["messages"][0]["content"]:
            return _deepseek_response(content="Quick answer.")
        await asyncio.sleep(30)
        return _deepseek_response(content="Slow answer.")

    with patch("httpx.AsyncClient.post", new=fake_post):
        events = [json.loads(l) for l in client.post("/api/humanize/stream", json={"text": SAMPLE_TEXT}).text.splitlines()]
    picked = next(e for e in events if e.get("stage") == "picked")
    assert (picked["tried"], picked["skipped"]) == (1, 2)


def test_original_is_checked_while_the_rewrites_are_still_being_written(fake_detector):
    import asyncio

    from app.services.checker import analyze_text, overall_score
    from app.services.humanizer import humanize_until_clear
    import app.services.humanizer as hz

    fake_detector.by_marker = {"orig": 0.9, "good": 0.1}
    order: list[str] = []

    async def analyze(text, background=False):
        order.append(f"analyze:{text[:4]}")
        return analyze_text(text)

    async def quick_score(text, background=False):
        order.append(f"quick:{text[:4]}")
        return overall_score(text)

    async def fake_chat(messages, temperature, usage):
        order.append("chat")
        await asyncio.sleep(0.05)
        return "good rewrite text here.", "stop"

    original_chat = hz._chat
    hz._chat = fake_chat
    try:
        asyncio.run(humanize_until_clear("orig text goes here.", "natural", "medium", analyze, quick_score))
    finally:
        hz._chat = original_chat
    # The original's check is already running while the rewrites are still being written.
    assert order.index("analyze:orig") < order.index("quick:good")
    assert order.index("chat") < order.index("quick:good")


# --- progress streams -------------------------------------------------------------------------


def _events(response):
    import json

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/x-ndjson")
    assert response.headers["x-accel-buffering"] == "no"
    return [json.loads(line) for line in response.text.splitlines() if line.strip()]


def test_humanize_stream_reports_each_stage_then_the_result(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Candidate": 0.8, "Second": 0.85, "Refined": 0.25}
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.", "Second A.", "Second B.", "Second C.", "Refined text.")
    with patch("httpx.AsyncClient.post", new=mock):
        events = _events(client.post("/api/humanize/stream", json={"text": LONG_TEXT}))
    stages = [e["stage"] for e in events if e["type"] == "progress"]
    for expected in ("writing", "writing_more", "candidate_written", "candidate_scored", "picked", "analyzing_winner", "refining", "refined"):
        assert expected in stages, expected
    assert stages.index("writing") < stages.index("picked") < stages.index("refining")
    assert "original_scored" in stages
    picked = next(e for e in events if e.get("stage") == "picked")
    assert picked["total"] == 6 and picked["skipped"] == 0  # both batches were written
    scored = [e for e in events if e.get("stage") == "candidate_scored"]
    assert [e["done"] for e in scored] == [1, 2, 3, 4, 5, 6]
    refined = next(e for e in events if e.get("stage") == "refined")
    assert refined["kept"] is True and refined["score"] == 25.0
    result = events[-1]
    assert result["type"] == "result"
    assert result["data"]["humanized_text"] == "Refined text."
    assert result["data"]["after_check"]["overall_score"] == 25.0


def test_humanize_stream_reports_a_service_error_as_an_error_event(server_key):
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_deepseek_response(status=402))):
        events = _events(client.post("/api/humanize/stream", json={"text": SAMPLE_TEXT}))
    assert events[-1] == {"type": "error", "status": 503, "detail": "The rewriting service is out of credit. Please try again later."}
    assert "sk-server" not in str(events)


def test_humanize_stream_refuses_up_front_when_the_server_cannot_rewrite(monkeypatch):
    monkeypatch.setattr("app.services.humanizer.get_settings", lambda: _settings(""))
    response = client.post("/api/humanize/stream", json={"text": SAMPLE_TEXT})
    assert response.status_code == 503  # a normal HTTP error, not a stream


def test_humanize_stream_refuses_up_front_while_the_detector_is_loading(server_key, monkeypatch):
    from app.services.detector import AIDetector

    monkeypatch.setattr(AIDetector, "state", property(lambda self: "loading"))
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_deepseek_response())) as mock_post:
        response = client.post("/api/humanize/stream", json={"text": SAMPLE_TEXT})
    assert response.status_code == 503
    assert response.headers["retry-after"] == "30"
    assert mock_post.await_count == 0  # no rewrite credit spent when the result couldn't be checked


def test_second_batch_is_written_from_the_original_and_can_win(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Candidate": 0.8, "Fresh": 0.1}
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.", "Fresh draft.", "Fresh two.", "Fresh three.")
    with patch("httpx.AsyncClient.post", new=mock):
        data = client.post("/api/humanize", json={"text": SAMPLE_TEXT}).json()
    second = [c.kwargs["json"]["messages"] for c in mock.call_args_list[3:6]]
    assert all(m[1]["content"] == SAMPLE_TEXT for m in second)  # from the source, not from a draft
    first = [c.kwargs["json"]["messages"][0]["content"] for c in mock.call_args_list[:3]]
    assert len({m[0]["content"] for m in second}) == 3  # three different voices
    assert not {m[0]["content"] for m in second} & set(first)  # none repeated from the first batch
    assert data["humanized_text"].startswith("Fresh")
    assert data["after_check"]["overall_score"] <= 20.0


def test_no_second_batch_when_the_first_is_already_good(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Candidate": 0.2}
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.")
    with patch("httpx.AsyncClient.post", new=mock):
        client.post("/api/humanize", json={"text": SAMPLE_TEXT})
    assert mock.await_count == 3


# --- spending guards, early preview -------------------------------------------------------------


def test_humanize_is_limited_per_minute(server_key, fake_detector):
    fake_detector.prob = 0.1
    mock = _sequenced(*(["Candidate A."] * 60))
    with patch("httpx.AsyncClient.post", new=mock):
        codes = [client.post("/api/humanize", json={"text": SAMPLE_TEXT}).status_code for _ in range(7)]
    assert codes[:6] == [200] * 6 and codes[6] == 429


def test_daily_token_cap_stops_the_humanizer_and_counts_usage(server_key, fake_detector, monkeypatch):
    from app import security
    from app.main import get_settings

    fake_detector.prob = 0.1
    monkeypatch.setattr(get_settings(), "humanize_daily_token_cap", 500)
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.")
    with patch("httpx.AsyncClient.post", new=mock):
        assert client.post("/api/humanize", json={"text": SAMPLE_TEXT}).status_code == 200
    assert security.humanize_budget.used > 0  # tokens from that request were counted
    security.humanize_budget.add(1000)
    blocked = client.post("/api/humanize", json={"text": SAMPLE_TEXT})
    assert blocked.status_code == 503 and "daily limit" in blocked.json()["detail"]
    assert client.post("/api/humanize/stream", json={"text": SAMPLE_TEXT}).status_code == 503


def test_daily_token_cap_of_zero_means_unlimited(server_key, fake_detector, monkeypatch):
    from app import security
    from app.main import get_settings

    fake_detector.prob = 0.1
    monkeypatch.setattr(get_settings(), "humanize_daily_token_cap", 0)
    security.humanize_budget.add(10**9)
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.")
    with patch("httpx.AsyncClient.post", new=mock):
        assert client.post("/api/humanize", json={"text": SAMPLE_TEXT}).status_code == 200


def test_stream_previews_each_better_version_as_it_is_found(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "Candidate A": 0.7, "Candidate B": 0.5, "Candidate C": 0.6}
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.")
    with patch("httpx.AsyncClient.post", new=mock):
        events = _events(client.post("/api/humanize/stream", json={"text": SAMPLE_TEXT}))
    previews = [e for e in events if e.get("stage") == "preview"]
    assert [p["score"] for p in previews] == sorted((p["score"] for p in previews), reverse=True)  # only ever better
    assert previews and previews[-1]["text"] == "Candidate B."
    assert all("text" in p and "voice" in p for p in previews)


def test_refinement_message_lists_flagged_passages_only_when_it_saves_nothing_to_drop_them():
    from types import SimpleNamespace as NS

    from app.services.humanizer import _refinement_message

    draft = "Calm opening line that is fine here. " * 5 + "Flagged sentence about synergy."
    mixed = NS(overall_score=60.0, sentences=[NS(text="Flagged sentence about synergy.", ai_score=90.0), NS(text="Calm.", ai_score=5.0)])
    msg = _refinement_message(draft, mixed)
    assert "Rewrite ONLY the flagged passages" in msg and "FLAGGED PASSAGES:\n- Flagged sentence about synergy." in msg
    all_flagged = NS(overall_score=95.0, sentences=[NS(text=draft, ai_score=95.0)])
    msg = _refinement_message(draft, all_flagged)
    assert "FLAGGED PASSAGES" not in msg and msg.count(draft) == 1  # the draft is sent once


def test_short_text_is_not_refined(server_key, fake_detector):
    fake_detector.prob = 0.8
    mock = _sequenced("Candidate A.", "Candidate B.", "Candidate C.", "Second A.", "Second B.", "Second C.", "Refined text.")
    with patch("httpx.AsyncClient.post", new=mock):
        data = client.post("/api/humanize", json={"text": SAMPLE_TEXT}).json()
    assert mock.await_count == 6  # two batches, no refinement: it would only repeat a full rewrite
    assert not any("rewritten" in n and "more time" in n for n in data["notes"])


def test_cached_prompt_tokens_are_counted(server_key, fake_detector):
    from app.services.humanizer import TokenUsage

    usage = TokenUsage()
    usage.add({"prompt_tokens": 500, "completion_tokens": 40, "prompt_cache_hit_tokens": 380})
    usage.add({"prompt_tokens": 500, "completion_tokens": 40})
    assert (usage.tokens_in, usage.tokens_cached) == (1000, 380)
