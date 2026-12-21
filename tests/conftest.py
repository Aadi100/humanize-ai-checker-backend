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
        security.humanize_hourly_limiter,
        security.visit_rate_limiter,
        security.stats_rate_limiter,
        security.plagiarism_rate_limiter,
        security.contact_rate_limiter,
    ):
        limiter._hits.clear()
    security.humanize_budget.reset()


class FakeDetector:
    """Stands in for the 1.7 GB model in unit tests. `prob` is returned for every text unless a
    text contains a key of `by_marker`, in which case that value is used."""

    def __init__(self):
        self.prob = 0.5
        self.by_marker: dict[str, float] = {}
        self.calls: list[list[str]] = []

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def probabilities(self, texts: list[str], progress=None, background=False) -> list[float]:
        self.calls.append(list(texts))
        out = []
        for i, t in enumerate(texts, start=1):
            hits = [p for marker, p in self.by_marker.items() if marker in t]
            out.append(sum(hits) / len(hits) if hits else self.prob)
            if progress:
                progress(i, len(texts))
        return out


def pytest_configure(config):
    config.addinivalue_line("markers", "real_model: runs the real detector model (set RUN_MODEL_TESTS=1)")


@pytest.fixture(autouse=True)
def fake_detector(request, monkeypatch):
    """Unit tests use FakeDetector; tests marked real_model use the real model."""
    if request.node.get_closest_marker("real_model"):
        yield None
        return
    from app.services.detector import AIDetector, detector

    fake = FakeDetector()
    monkeypatch.setattr(AIDetector, "state", property(lambda self: "ready"))
    monkeypatch.setattr(detector, "start_background_load", lambda: None)
    monkeypatch.setattr(detector, "count_tokens", fake.count_tokens)
    monkeypatch.setattr(detector, "probabilities", fake.probabilities)
    yield fake
