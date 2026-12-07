from fastapi.testclient import TestClient
from app.main import app
from app.services.checker import analyze_text

client = TestClient(app)


ROBOTIC_SAMPLE = (
    "In today's fast-paced world, artificial intelligence plays a crucial role in modern software development. "
    "Furthermore, organizations must delve into comprehensive strategies to leverage nuanced automation effectively. "
    "Moreover, this multifaceted transformation is a testament to technological progress that underscores innovation. "
    "In conclusion, adopting these seamless workflows is paramount for long-term success."
)

HUMAN_SAMPLE = (
    "Honestly, I didn't expect the deploy to work on the first try. "
    "We spent half of Tuesday chasing a weird CORS bug in local dev, and it turned out to be a missing slash! "
    "Once we fixed that, everything clicked. Short feedback loops make all the difference when you're shipping fast."
)


def test_robotic_text_scores_higher_than_human_text():
    robotic = analyze_text(ROBOTIC_SAMPLE)
    human = analyze_text(HUMAN_SAMPLE)

    assert robotic.overall_score > human.overall_score
    assert robotic.overall_score >= 60.0
    assert robotic.metrics.cliche_count >= 5
    assert human.metrics.burstiness > robotic.metrics.burstiness
    assert len(robotic.sentences) == 4


def test_ml_detector_fallback_warning_when_ml_missing(monkeypatch):
    monkeypatch.setattr("app.services.checker.is_ml_installed", lambda: False)
    result = analyze_text(ROBOTIC_SAMPLE, use_ml_detector=True)

    assert result.metrics.ml_ai_probability is None
    assert any("Deep Scan (ML) skipped" in w for w in result.warnings)


def test_check_endpoint_and_security_headers():
    response = client.post("/api/check", json={"text": ROBOTIC_SAMPLE, "use_ml_detector": False})
    assert response.status_code == 200
    assert response.headers["x-content-type-options"] == "nosniff"
    assert response.headers["x-frame-options"] == "DENY"
    assert response.headers["cache-control"] == "no-store"

    data = response.json()
    assert data["verdict"] in ("Likely AI", "Mixed / Edited", "Likely Human")
    assert "metrics" in data
    assert len(data["sentences"]) == 4


def test_empty_and_whitespace_text_rejected():
    assert client.post("/api/check", json={"text": "", "use_ml_detector": False}).status_code == 422
    assert client.post("/api/check", json={"text": "   \n\t  ", "use_ml_detector": False}).status_code == 422


def test_control_characters_sanitized():
    response = client.post("/api/check", json={"text": "Hello\x00 world\x07!", "use_ml_detector": False})
    assert response.status_code == 200
    assert response.json()["sentences"][0]["text"] == "Hello world!"
