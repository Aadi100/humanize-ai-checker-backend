"""Regression tests for paragraph handling, grammar guards, proxy IPs, rate limiter memory,
analytics reconnect backoff and the ML result cache."""

import time
from types import SimpleNamespace
from unittest.mock import MagicMock
from pymongo.errors import ServerSelectionTimeoutError
from pydantic import SecretStr
from app.security import SlidingWindowRateLimiter, get_client_ip
from app.services import checker
from app.services.analytics import AnalyticsService
from app.services.humanizer import humanize_fast


def _request(peer: str, xff: str | None = None):
    headers = {"x-forwarded-for": xff} if xff is not None else {}
    return SimpleNamespace(client=SimpleNamespace(host=peer), headers=headers)


# --- Humanizer ---------------------------------------------------------------


def test_fast_mode_preserves_paragraph_breaks():
    text = (
        "Furthermore, the first paragraph talks about planning.\n\n"
        "Moreover, the second paragraph covers execution and results."
    )
    rewritten, _ = humanize_fast(text, tone="natural", strength="strong")
    paragraphs = rewritten.split("\n\n")
    assert len(paragraphs) == 2
    assert paragraphs[0].startswith("Also,")
    assert paragraphs[1].startswith("Plus,")


def test_leading_cliche_removed_mid_text_still_capitalized():
    text = "First line here.\n\nIn today's fast-paced world, teams move quickly."
    rewritten, _ = humanize_fast(text, tone="natural", strength="light")
    assert rewritten.split("\n\n")[1].startswith("Teams")


def test_contractions_not_applied_before_clause_end():
    rewritten, _ = humanize_fast("That is what it is. It is fine.", tone="casual", strength="medium")
    assert "what it is." in rewritten
    assert "That's" in rewritten
    assert "It's fine" in rewritten


def test_noun_leverage_and_foster_care_untouched():
    text = "We gained leverage over rivals. Foster care is vital. We leverage tools to foster growth."
    rewritten, _ = humanize_fast(text, tone="professional", strength="light")
    assert "gained leverage over" in rewritten
    assert "Foster care" in rewritten
    assert "We use tools to encourage growth" in rewritten


# --- Client IP / rate limiter -----------------------------------------------


def test_client_ip_ignores_forwarded_header_without_trusted_proxy(monkeypatch):
    monkeypatch.setattr("app.security.get_settings", lambda: SimpleNamespace(trusted_proxy_count=0))
    assert get_client_ip(_request("10.0.0.1", "203.0.113.9")) == "10.0.0.1"


def test_client_ip_uses_rightmost_trusted_hop(monkeypatch):
    monkeypatch.setattr("app.security.get_settings", lambda: SimpleNamespace(trusted_proxy_count=1))
    # Client spoofs "1.1.1.1"; the proxy appended the real address last.
    assert get_client_ip(_request("10.0.0.1", "1.1.1.1, 203.0.113.9")) == "203.0.113.9"
    # Garbage or missing header falls back to the socket peer.
    assert get_client_ip(_request("10.0.0.1", "not-an-ip")) == "10.0.0.1"
    assert get_client_ip(_request("10.0.0.1")) == "10.0.0.1"


def test_rate_limiter_evicts_idle_buckets(monkeypatch):
    monkeypatch.setattr("app.security.get_settings", lambda: SimpleNamespace(trusted_proxy_count=0))
    limiter = SlidingWindowRateLimiter(max_requests=5, window_seconds=1)
    for i in range(50):
        limiter.check(_request(f"198.51.100.{i}"))
    assert len(limiter._hits) == 50

    limiter._last_sweep -= 3600  # force a sweep on the next call
    for bucket in limiter._hits.values():
        bucket[0] -= 3600  # make every hit expire
    limiter.check(_request("192.0.2.1"))
    assert set(limiter._hits) == {"192.0.2.1"}


# --- Analytics ----------------------------------------------------------------


def test_analytics_backs_off_after_failed_connect(monkeypatch):
    settings = SimpleNamespace(
        mongodb_uri=SecretStr("mongodb://localhost:1"),
        mongodb_db_name="test",
        site_id="humanizer",
        analytics_salt=SecretStr(""),
    )
    monkeypatch.setattr("app.services.analytics.get_settings", lambda: settings)
    failing_client = MagicMock()
    failing_client.__getitem__.return_value.__getitem__.return_value.create_index.side_effect = (
        ServerSelectionTimeoutError("down")
    )
    factory = MagicMock(return_value=failing_client)
    monkeypatch.setattr("app.services.analytics.MongoClient", factory)

    service = AnalyticsService()
    assert service._record_event_sync("visit", "203.0.113.5") is False
    assert service._record_event_sync("visit", "203.0.113.5") is False
    assert factory.call_count == 1  # second call skipped thanks to backoff

    service._next_retry_at = time.monotonic() - 1
    service._record_event_sync("visit", "203.0.113.5")
    assert factory.call_count == 2


def test_persisted_salt_used_when_env_salt_missing(monkeypatch):
    settings = SimpleNamespace(
        mongodb_uri=SecretStr("mongodb://localhost:27017"),
        mongodb_db_name="test",
        site_id="humanizer",
        analytics_salt=SecretStr(""),
    )
    monkeypatch.setattr("app.services.analytics.get_settings", lambda: settings)
    client = MagicMock()
    db = client.__getitem__.return_value
    db.__getitem__.return_value.find_one_and_update.return_value = {"value": "persisted-salt"}
    monkeypatch.setattr("app.services.analytics.MongoClient", MagicMock(return_value=client))

    service = AnalyticsService()
    service._connect_sync()
    assert service._salt == "persisted-salt"
    salt_filter = db.__getitem__.return_value.find_one_and_update.call_args.args[0]
    assert salt_filter == {"_id": "visitor_salt:humanizer"}


def test_events_are_tagged_and_stats_filtered_by_site(monkeypatch):
    """Several websites share one database: writes carry SITE_ID and every read filters on it."""
    settings = SimpleNamespace(
        mongodb_uri=SecretStr("mongodb://localhost:27017"),
        mongodb_db_name="shared",
        site_id="humanizer",
        analytics_salt=SecretStr("fixed-salt"),
    )
    monkeypatch.setattr("app.services.analytics.get_settings", lambda: settings)
    client = MagicMock()
    collection = client.__getitem__.return_value.__getitem__.return_value
    collection.aggregate.side_effect = lambda pipeline: iter([])
    monkeypatch.setattr("app.services.analytics.MongoClient", MagicMock(return_value=client))

    service = AnalyticsService()
    assert service._record_event_sync("check", "203.0.113.9", word_count=120) is True
    inserted = collection.insert_one.call_args.args[0]
    assert inserted["site"] == "humanizer"

    service._get_stats_sync(days=7)
    pipelines = [c.args[0] for c in collection.aggregate.call_args_list]
    assert pipelines, "stats should run aggregations"
    for pipeline in pipelines:
        assert pipeline[0]["$match"]["site"] == "humanizer"


# --- ML cache -------------------------------------------------------------------


def test_ml_detector_result_is_cached(monkeypatch):
    calls = []

    def fake_detector(text, model_name):
        calls.append(text)
        return 77.0

    monkeypatch.setattr(checker, "_run_ml_detector", fake_detector)
    checker._ml_cache.clear()
    assert checker._cached_ml_probability("same text", "m") == 77.0
    assert checker._cached_ml_probability("same text", "m") == 77.0
    assert len(calls) == 1
    assert all("same text" not in key for key in checker._ml_cache)
