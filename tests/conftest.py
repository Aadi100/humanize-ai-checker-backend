from unittest.mock import AsyncMock
import pytest
from app import security


@pytest.fixture(autouse=True)
def isolate_analytics_from_live_db(monkeypatch):
    """Prevent unit tests from writing synthetic events to the live MongoDB database."""
    monkeypatch.setattr("app.main.analytics_service.record_event", AsyncMock(return_value=True))
    monkeypatch.setattr("app.main.analytics_service.save_contact_message", AsyncMock(return_value=True))


@pytest.fixture(autouse=True)
def reset_rate_limiters():
    """Each test starts with empty rate-limit buckets."""
    for limiter in (
        security.check_rate_limiter,
        security.humanize_rate_limiter,
        security.visit_rate_limiter,
        security.stats_rate_limiter,
        security.plagiarism_rate_limiter,
        security.contact_rate_limiter,
    ):
        limiter._hits.clear()
