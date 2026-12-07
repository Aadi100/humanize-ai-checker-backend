from unittest.mock import AsyncMock, patch
from fastapi.testclient import TestClient
from pydantic import SecretStr
from app.main import app
from app.services.humanizer import humanize_fast

client = TestClient(app)


SAMPLE_TEXT = (
    "In today's fast-paced world, it is important to note that teams utilize automation. "
    "Furthermore, they do not always delve into why a workflow cannot scale, and they leverage rigid tools "
    "that make every deployment feel slow and overly complicated."
)


def test_fast_mode_replaces_cliches_and_applies_contractions():
    rewritten, notes = humanize_fast(SAMPLE_TEXT, tone="casual", strength="strong")

    lowered = rewritten.lower()
    assert "utilize" not in lowered
    assert "delve" not in lowered
    assert "furthermore" not in lowered
    assert "don't" in lowered or "can't" in lowered
    assert len(notes) >= 2


def test_academic_tone_avoids_casual_contractions():
    text = "Researchers do not utilize outdated baselines and cannot ignore variance."
    rewritten, _ = humanize_fast(text, tone="academic", strength="medium")

    assert "don't" not in rewritten.lower()
    assert "can't" not in rewritten.lower()
    assert "use" in rewritten.lower()


def test_capabilities_endpoint_exposes_only_booleans():
    response = client.get("/api/capabilities")
    assert response.status_code == 200
    body = response.json()
    assert set(body.keys()) == {"fast", "cloud", "local", "web_search"}
    assert all(isinstance(v, bool) for v in body.values())
    assert body["fast"] is True
    assert isinstance(body["cloud"], bool)
    assert isinstance(body["local"], bool)


def test_humanize_fast_endpoint_returns_before_and_after():
    response = client.post(
        "/api/humanize",
        json={"text": SAMPLE_TEXT, "mode": "fast", "tone": "natural", "strength": "strong"},
    )
    assert response.status_code == 200
    body = response.json()
    assert body["mode_used"] == "fast"
    assert body["after_check"]["overall_score"] <= body["before_check"]["overall_score"]


def test_humanize_cloud_missing_server_key_returns_503(monkeypatch):
    fake_settings = type(
        "S",
        (),
        {
            "deepseek_api_key": SecretStr(""),
            "deepseek_base_url": "https://api.deepseek.com",
            "deepseek_model": "deepseek-chat",
        },
    )()
    monkeypatch.setattr("app.services.humanizer.get_settings", lambda: fake_settings)
    response = client.post(
        "/api/humanize",
        json={"text": SAMPLE_TEXT, "mode": "cloud", "tone": "natural", "strength": "medium"},
    )
    assert response.status_code == 503
    assert "Smart AI mode is not enabled" in response.json()["detail"]


def test_humanize_cloud_uses_server_key_only_and_ignores_client_headers(monkeypatch):
    fake_settings = type(
        "S",
        (),
        {
            "deepseek_api_key": SecretStr("sk-server-only-key-12345"),
            "deepseek_base_url": "https://api.deepseek.com",
            "deepseek_model": "deepseek-chat",
        },
    )()
    monkeypatch.setattr("app.services.humanizer.get_settings", lambda: fake_settings)

    fake_json = {
        "choices": [
            {"message": {"content": "Teams today use automation without always stopping to ask why a workflow fails to scale."}}
        ]
    }
    mock_response = AsyncMock()
    mock_response.status_code = 200
    mock_response.json = lambda: fake_json

    with patch("httpx.AsyncClient.post", new=AsyncMock(return_value=mock_response)) as mock_post:
        response = client.post(
            "/api/humanize",
            headers={"X-API-Key": "sk-attacker-injected-key"},
            json={
                "text": SAMPLE_TEXT,
                "mode": "cloud",
                "tone": "natural",
                "strength": "medium",
            },
        )
    assert response.status_code == 200
    sent_auth = mock_post.call_args.kwargs["headers"]["Authorization"]
    assert sent_auth == "Bearer sk-server-only-key-12345"
    data = response.json()
    assert data["mode_used"] == "cloud"
    assert "Teams today use automation" in data["humanized_text"]
