import pytest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from fastapi.testclient import TestClient
from pydantic import SecretStr
from app.main import app
from app.services import plagiarism
from app.services.plagiarism import (
    SourceIndex,
    _Source,
    build_query_phrase,
    classify,
    safe_http_url,
    select_query_sentences,
)

client = TestClient(app)

REFERENCE = (
    "The industrial revolution transformed rural economies into urban manufacturing centers. "
    "Steam power allowed factories to operate far from rivers and streams. "
    "Child labor was widespread until reform laws limited working hours in the 1840s.\n\n"
    "Historians still debate whether living standards rose or fell for the working class during this period."
)

ESSAY = (
    # exact copy
    "The industrial revolution transformed rural economies into urban manufacturing centers. "
    # near copy (two words changed)
    "Steam power let factories operate far from rivers and streams. "
    # original
    "My grandmother grew up on a farm and never once saw a factory floor.\n\n"
    # original
    "I think the bigger question is how ordinary families experienced these changes day to day."
)


def _settings(tavily_key: str = "", max_queries: int = 8):
    return SimpleNamespace(
        tavily_api_key=SecretStr(tavily_key),
        plagiarism_max_web_queries=max_queries,
        trusted_proxy_count=0,
    )


# --- Core matching ----------------------------------------------------------


def test_reference_match_classifies_exact_near_and_original():
    res = client.post(
        "/api/plagiarism",
        json={"text": ESSAY, "references": [{"name": "History notes", "text": REFERENCE}]},
    )
    assert res.status_code == 200
    body = res.json()
    types = [s["match_type"] for s in body["sentences"]]
    assert types[0] == "exact"
    assert types[1] in ("near", "exact")
    assert types[2] == "none"
    assert types[3] == "none"

    assert body["sentences"][0]["matches"][0]["source_id"] == "ref-1"
    assert "industrial revolution" in body["sentences"][0]["matches"][0]["matched_text"]
    assert body["sentences"][3]["paragraph"] == 1

    assert 20.0 < body["similarity_percent"] < 80.0
    assert body["sources"][0]["name"] == "History notes"
    assert body["sources"][0]["type"] == "reference"
    assert body["sources"][0]["matched_sentences"] == 2
    assert body["web_search_used"] is False


def test_original_essay_scores_zero():
    original = "Bananas are my favourite fruit because they travel well in a backpack. " * 2
    res = client.post("/api/plagiarism", json={"text": original, "references": [{"text": REFERENCE}]})
    body = res.json()
    assert body["similarity_percent"] == 0.0
    assert body["verdict"] == "Original"
    assert body["sources"] == []


def test_sentence_straddling_reference_boundary_is_detected():
    straddle = "Steam power allowed factories to operate far from rivers and streams, and child labor was widespread."
    index = SourceIndex()
    index.add_reference(_Source(id="ref-1", type="reference", name="r"), REFERENCE)
    matches = index.match(plagiarism.normalize_tokens(straddle))
    assert matches and classify(matches[0][1]) in ("near", "exact")


def test_short_generic_sentences_are_not_flagged():
    res = client.post(
        "/api/plagiarism",
        json={"text": "Thank you very much.", "references": [{"text": "Thank you very much. Goodbye."}]},
    )
    assert res.json()["sentences"][0]["match_type"] == "none"


def test_requires_reference_or_web_search():
    res = client.post("/api/plagiarism", json={"text": ESSAY})
    assert res.status_code == 400


def test_web_only_without_key_returns_503(monkeypatch):
    monkeypatch.setattr("app.services.plagiarism.get_settings", lambda: _settings(""))
    res = client.post("/api/plagiarism", json={"text": ESSAY, "search_web": True})
    assert res.status_code == 503


def test_reference_limits_enforced():
    refs = [{"text": "x " * 10}] * 4
    assert client.post("/api/plagiarism", json={"text": ESSAY, "references": refs}).status_code == 422
    big = [{"text": "a" * 100_001}]
    assert client.post("/api/plagiarism", json={"text": ESSAY, "references": big}).status_code == 422


# --- Web search -------------------------------------------------------------------


def test_safe_http_url_rejects_dangerous_schemes():
    assert safe_http_url("https://example.com/a?b=1") == "https://example.com/a?b=1"
    assert safe_http_url("javascript:alert(1)") is None
    assert safe_http_url("data:text/html,hi") is None
    assert safe_http_url("//example.com") is None
    assert safe_http_url(None) is None


def test_query_phrase_is_quoted_and_bounded():
    q = build_query_phrase("One two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen.")
    assert q.startswith('"') and q.endswith('"')
    assert len(q.strip('"').split()) == 14


def test_query_selection_spreads_and_limits():
    sentences = [f"This is sentence number {i} and it has plenty of words in it." for i in range(20)]
    picks = select_query_sentences(sentences, 5)
    assert len(picks) == 5
    assert picks[0] == 0 and picks[-1] >= 12


def _tavily_response(results, status=200):
    resp = MagicMock()
    resp.status_code = status
    resp.json = lambda: {"query": "q", "results": results, "response_time": 0.5}
    return resp


def test_web_search_matches_snippets_and_exposes_safe_links(monkeypatch):
    plagiarism._web_cache.clear()
    monkeypatch.setattr("app.services.plagiarism.get_settings", lambda: _settings("tvly-test-key-123"))
    monkeypatch.setattr("app.main.is_web_search_enabled", lambda: True)

    results = [
        {
            "url": "https://history.example.org/industrial",
            "title": "The <strong>Industrial</strong> Revolution",
            "content": "The industrial revolution transformed rural economies into urban manufacturing centers. Read more"
            " [...] Steam power allowed factories to operate far from rivers and streams.",
            "score": 0.91,
        },
        {"url": "javascript:alert(1)", "title": "evil", "content": "The industrial revolution transformed rural economies"},
    ]
    mock_post = AsyncMock(return_value=_tavily_response(results))
    with patch("httpx.AsyncClient.post", new=mock_post):
        res = client.post("/api/plagiarism", json={"text": ESSAY, "search_web": True})

    assert res.status_code == 200
    body = res.json()
    assert body["web_search_used"] is True
    assert body["web_queries"] >= 1
    # API key sent server-side only, query is a quoted phrase
    call = mock_post.call_args
    assert call.kwargs["headers"]["Authorization"] == "Bearer tvly-test-key-123"
    assert call.kwargs["json"]["query"].startswith('"')
    assert call.kwargs["json"]["exact_match"] is True

    assert [s["type"] for s in body["sources"]] == ["web"]
    assert body["sources"][0]["url"] == "https://history.example.org/industrial"
    assert body["sources"][0]["name"] == "The Industrial Revolution"
    assert body["sentences"][0]["match_type"] == "exact"
    # Sentence 2 was matched via the second content chunk
    assert body["sentences"][1]["match_type"] in ("near", "exact")
    assert "javascript" not in res.text


@pytest.mark.parametrize("status", [429, 432, 433])
def test_web_search_quota_error_degrades_gracefully(monkeypatch, status):
    plagiarism._web_cache.clear()
    monkeypatch.setattr("app.services.plagiarism.get_settings", lambda: _settings("tvly-test-key-123"))
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_tavily_response([], status=status))):
        res = client.post(
            "/api/plagiarism",
            json={"text": ESSAY, "search_web": True, "references": [{"text": REFERENCE}]},
        )
    assert res.status_code == 200
    body = res.json()
    assert any("quota" in w for w in body["warnings"])
    # Reference comparison still ran
    assert body["sentences"][0]["match_type"] == "exact"


def test_web_results_are_cached(monkeypatch):
    plagiarism._web_cache.clear()
    monkeypatch.setattr("app.services.plagiarism.get_settings", lambda: _settings("tvly-test-key-123", max_queries=1))
    monkeypatch.setattr("app.main.is_web_search_enabled", lambda: True)
    mock_post = AsyncMock(return_value=_tavily_response([]))
    with patch("httpx.AsyncClient.post", new=mock_post):
        client.post("/api/plagiarism", json={"text": ESSAY, "search_web": True})
        client.post("/api/plagiarism", json={"text": ESSAY, "search_web": True})
    # First request: exact-phrase search, then the keyword fallback. Second request: both cached.
    assert mock_post.await_count == 2
    assert mock_post.call_args_list[0].kwargs["json"]["exact_match"] is True
    assert mock_post.call_args_list[1].kwargs["json"]["exact_match"] is False
    assert not mock_post.call_args_list[1].kwargs["json"]["query"].startswith('"')


def _web_settings(monkeypatch, max_queries=8):
    plagiarism._web_cache.clear()
    monkeypatch.setattr("app.services.plagiarism.get_settings", lambda: _settings("tvly-test-key-123", max_queries))
    monkeypatch.setattr("app.main.is_web_search_enabled", lambda: True)


def test_full_page_text_is_compared_not_just_the_snippet(monkeypatch):
    """The snippet only covers sentence 1; sentence 2's source text is elsewhere on the page."""
    _web_settings(monkeypatch)
    page = {
        "url": "https://history.example.org/full",
        "title": "Full page",
        "content": "The industrial revolution transformed rural economies into urban manufacturing centers.",
        "raw_content": "Intro paragraph about the era.\n\n" + REFERENCE + "\n\nFooter links.",
    }
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_tavily_response([page]))) as mock_post:
        body = client.post("/api/plagiarism", json={"text": ESSAY, "search_web": True}).json()
    assert mock_post.call_args.kwargs["json"]["include_raw_content"] == "text"
    assert body["sentences"][0]["match_type"] == "exact"
    assert body["sentences"][1]["match_type"] in ("near", "exact")  # only in raw_content
    assert body["sentences"][2]["match_type"] == "none"
    assert any("full text" in w for w in body["warnings"])


def test_keyword_fallback_finds_reworded_source(monkeypatch):
    """No page contains the exact phrase, but a keyword search finds the page it was reworded from."""
    _web_settings(monkeypatch)
    page = {"url": "https://history.example.org/src", "title": "Source", "content": "", "raw_content": REFERENCE}

    async def fake_post(self, url, json, headers):
        return _tavily_response([page] if json["exact_match"] is False else [])

    with patch("httpx.AsyncClient.post", new=fake_post):
        body = client.post("/api/plagiarism", json={"text": ESSAY, "search_web": True}).json()
    assert body["sentences"][1]["match_type"] in ("near", "exact")
    assert body["sources"][0]["url"] == "https://history.example.org/src"


DISTINCT_SENTENCES = [
    "The lighthouse keeper counted seven ships before the fog rolled in from the bay.",
    "Our chemistry teacher kept a jar of marbles on the windowsill for reasons nobody knew.",
    "Grandpa insisted the tractor ran better on cold mornings than on warm afternoons.",
    "The bakery on Elm Street sells out of rye bread by nine most Saturdays.",
    "Nobody expected the chess club to beat the debate team at bowling.",
    "A single heron stood motionless at the edge of the drainage canal.",
    "The museum guard hummed opera whenever the galleries were nearly empty.",
    "Her cousin repaired vintage radios in a garage behind the hardware store.",
    "The committee postponed the vote until the auditor finished reviewing receipts.",
    "Thunder rattled the greenhouse panes while the tomatoes kept ripening anyway.",
    "The ferry schedule changes twice a year and confuses tourists every time.",
    "My neighbour trains carrier pigeons and swears they recognise his whistle.",
    "The orchestra tuned for twenty minutes because the hall was unusually humid.",
    "A borrowed ladder leaned against the barn for the whole of August.",
    "The librarian stamped each book twice out of long and stubborn habit.",
    "Fresh snow muffled the traffic noise until the ploughs came through at dawn.",
    "The old mill wheel still turns when the creek runs high in spring.",
    "Someone painted the fire hydrant purple and the council never found out who.",
    "The night bus driver knew every regular passenger by their coffee order.",
    "A stray dog followed the mail carrier along the entire coastal route.",
]


def test_later_rounds_search_only_unmatched_sentences(monkeypatch):
    """Budget 8, 20 eligible sentences. Round 1 spends half the budget on a spread sample; each
    later round searches only sentences still unmatched (rounds of 4, 2, 1 = 7 queries), never
    one already explained by a page found earlier."""
    _web_settings(monkeypatch, max_queries=8)
    essay = " ".join(DISTINCT_SENTENCES)
    page = {"url": "https://x.example/p", "title": "p", "content": "", "raw_content": " ".join(DISTINCT_SENTENCES[:10])}
    searched_phrases = []

    async def fake_post(self, url, json, headers):
        searched_phrases.append(json["query"])
        return _tavily_response([page] if json["exact_match"] else [])

    with patch("httpx.AsyncClient.post", new=fake_post):
        body = client.post("/api/plagiarism", json={"text": essay, "search_web": True}).json()
    assert body["web_queries"] == 7
    types = [s["match_type"] for s in body["sentences"]]
    assert all(t == "exact" for t in types[:10])
    assert all(t == "none" for t in types[10:])
    # After round 1, every search targets a sentence from the unmatched second half.
    later = searched_phrases[4:]
    assert later and all(any(w in " ".join(DISTINCT_SENTENCES[10:]) for w in [q.strip('"')]) for q in later)
