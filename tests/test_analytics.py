from datetime import datetime, timezone
from unittest.mock import AsyncMock
import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from app.main import app
from app.schemas import DailyStatsPoint, StatsResponse
from app.services.analytics import AnalyticsService, _hash_visitor

client = TestClient(app)


def test_visitor_hash_never_exposes_raw_ip():
    now = datetime(2026, 12, 6, 12, 0, tzinfo=timezone.utc)
    hashed = _hash_visitor("203.0.113.42", now)
    assert "203.0.113.42" not in hashed
    assert len(hashed) == 32
    # Deterministic within the same day
    assert hashed == _hash_visitor("203.0.113.42", now)


@pytest.mark.anyio
async def test_record_event_stores_no_user_text_or_raw_ip():
    service = AnalyticsService()
    inserted_docs = []

    class FakeCollection:
        def insert_one(self, doc):
            inserted_docs.append(doc)

    service._collection = FakeCollection()
    ok = await service.record_event(
        "humanize",
        "198.51.100.7",
        mode="fast",
        tone="natural",
        strength="strong",
        word_count=42,
        before_score=91.0,
        after_score=31.0,
        tokens_in=1200,
        tokens_out=450,
        api_calls=4,
    )
    assert ok is True
    assert len(inserted_docs) == 1
    doc = inserted_docs[0]
    assert doc["event_type"] == "humanize"
    assert doc["mode"] == "fast"
    assert doc["word_count"] == 42
    assert (doc["tokens_in"], doc["tokens_out"], doc["api_calls"]) == (1200, 450, 4)
    assert "198.51.100.7" not in str(doc)
    assert "text" not in doc


def test_visit_endpoint_records_event(monkeypatch):
    mock_record = AsyncMock(return_value=True)
    monkeypatch.setattr("app.main.analytics_service.record_event", mock_record)

    response = client.post("/api/visit")
    assert response.status_code == 200
    assert response.json() == {"recorded": True}
    assert mock_record.await_count == 1
    assert mock_record.await_args.args[0] == "visit"


def test_stats_requires_configured_token_and_auth(monkeypatch):
    # Unconfigured -> 503
    unconfigured = type("S", (), {"admin_stats_token": SecretStr("")})()
    monkeypatch.setattr("app.main.get_settings", lambda: unconfigured)
    assert client.get("/api/stats").status_code == 503

    # Configured -> 401 when missing or wrong
    configured = type("S", (), {"admin_stats_token": SecretStr("super-secret-admin-token")})()
    monkeypatch.setattr("app.main.get_settings", lambda: configured)
    assert client.get("/api/stats").status_code == 401
    assert client.get("/api/stats", headers={"X-Admin-Token": "wrong"}).status_code == 401

    # Valid token -> 200
    fake_stats = StatsResponse(
        total_visits=12,
        unique_visitors_total=7,
        unique_visitors_today=3,
        unique_visitors_7d=7,
        total_checks=9,
        total_humanizes=5,
        mode_breakdown={"fast": 4, "cloud": 1, "local": 0},
        avg_score_reduction=48.5,
        daily_series=[DailyStatsPoint(date="2026-12-06", visits=12, unique_visitors=7, checks=9, humanizes=5)],
    )
    monkeypatch.setattr("app.main.analytics_service.get_stats", AsyncMock(return_value=fake_stats))
    res = client.get("/api/stats", headers={"X-Admin-Token": "super-secret-admin-token"})
    assert res.status_code == 200
    assert res.json()["total_visits"] == 12
    assert res.json()["unique_visitors_today"] == 3
