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


def _deepseek_response(status: int = 200, content: str = REWRITE, finish_reason: str = "stop"):
    resp = MagicMock()
    resp.status_code = status
    resp.json = lambda: {"choices": [{"message": {"content": content}, "finish_reason": finish_reason}]}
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
    fake_detector.by_marker = {"fast-paced": 0.9, "Teams use": 0.2}
    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=_deepseek_response())) as mock_post:
        response = client.post(
            "/api/humanize",
            headers={"X-API-Key": "sk-attacker-injected-key"},
            json={"text": SAMPLE_TEXT, "tone": "casual", "strength": "strong"},
        )
    assert response.status_code == 200
    kwargs = mock_post.call_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer sk-server-only-key-12345"
    assert kwargs["json"]["temperature"] == 1.0
    assert kwargs["json"]["messages"][1]["content"] == SAMPLE_TEXT
    assert "relaxed and conversational" in kwargs["json"]["messages"][0]["content"]

    data = response.json()
    assert data["humanized_text"] == REWRITE
    assert data["before_check"]["overall_score"] == 90.0
    assert data["after_check"]["overall_score"] == 20.0
    assert any("DeepSeek" in n for n in data["notes"])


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


def _sequenced(*contents: str):
    return AsyncMock(side_effect=[_deepseek_response(content=c) for c in contents])


def test_still_flagged_rewrite_is_retried_and_best_version_wins(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "First pass": 0.8, "Second pass": 0.3}
    mock = _sequenced("First pass text.", "Second pass text.")
    with patch("httpx.AsyncClient.post", new=mock):
        data = client.post("/api/humanize", json={"text": SAMPLE_TEXT}).json()
    assert mock.await_count == 2
    assert data["humanized_text"] == "Second pass text."
    assert data["after_check"]["overall_score"] == 30.0
    assert any("80% → 30%" in n for n in data["notes"])


def test_worse_retry_never_replaces_better_rewrite(server_key, fake_detector):
    fake_detector.by_marker = {"fast-paced": 0.9, "First pass": 0.5, "Second pass": 0.9, "Third pass": 0.9}
    mock = _sequenced("First pass text.", "Second pass text.", "Third pass text.")
    with patch("httpx.AsyncClient.post", new=mock):
        data = client.post("/api/humanize", json={"text": SAMPLE_TEXT}).json()
    assert mock.await_count == 3  # first pass + MAX_REFINEMENTS
    assert data["humanized_text"] == "First pass text."


def test_refinement_failure_keeps_first_rewrite(server_key, fake_detector):
    fake_detector.prob = 0.8
    mock = AsyncMock(side_effect=[_deepseek_response(content="First pass text."), _deepseek_response(status=429)])
    with patch("httpx.AsyncClient.post", new=mock):
        response = client.post("/api/humanize", json={"text": SAMPLE_TEXT})
    assert response.status_code == 200
    assert response.json()["humanized_text"] == "First pass text."
