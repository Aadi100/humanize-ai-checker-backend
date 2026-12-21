import ipaddress
import re
import time
from datetime import datetime, timezone
from collections import deque
from threading import Lock
from fastapi import HTTPException, Request
from app.config import get_settings

# Strip ASCII control characters except tab, LF, CR
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_VALID_API_KEY_RE = re.compile(r"^[A-Za-z0-9._\-]{8,256}$")


def sanitize_text_input(text: str) -> str:
    """Remove unsafe control characters and reject empty/whitespace-only text."""
    cleaned = _CONTROL_CHARS_RE.sub("", text).strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")
    return cleaned


def validate_api_key(api_key: str | None) -> str | None:
    """Validate a server-configured API key so a malformed value can't inject headers."""
    if api_key is None:
        return None
    stripped = api_key.strip()
    if not stripped:
        return None
    if not _VALID_API_KEY_RE.match(stripped):
        # This is a server misconfiguration, not a client error.
        raise HTTPException(
            status_code=503,
            detail="This feature is misconfigured on the server. Please try again later.",
        )
    return stripped


def _parse_ip(value: str) -> str | None:
    candidate = value.strip()
    # Strip an optional port from IPv4 "1.2.3.4:5678"
    if candidate.count(":") == 1 and "." in candidate:
        candidate = candidate.split(":", 1)[0]
    candidate = candidate.strip("[]")
    try:
        return str(ipaddress.ip_address(candidate))
    except ValueError:
        return None


def get_client_ip(request: Request) -> str:
    """Return the real client IP.

    When TRUSTED_PROXY_COUNT=N (>0), the client address is the N-th entry from the
    right of X-Forwarded-For: each trusted proxy appends the address it received the
    connection from, so anything further left is client-controlled and spoofable.
    """
    peer = request.client.host if request.client else "unknown"
    trusted = get_settings().trusted_proxy_count
    if trusted <= 0:
        return peer

    forwarded = request.headers.get("x-forwarded-for", "")
    hops = [h for h in (part.strip() for part in forwarded.split(",")) if h]
    if len(hops) < trusted:
        return peer
    parsed = _parse_ip(hops[-trusted])
    return parsed or peer


class SlidingWindowRateLimiter:
    """Thread-safe in-memory sliding window rate limiter keyed by client IP."""

    _SWEEP_INTERVAL_SECONDS = 60.0

    def __init__(self, max_requests: int, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: dict[str, deque[float]] = {}
        self._lock = Lock()
        self._last_sweep = time.monotonic()

    def _sweep(self, cutoff: float) -> None:
        """Drop buckets whose hits have all expired so memory doesn't grow per unique IP."""
        stale = [ip for ip, bucket in self._hits.items() if not bucket or bucket[-1] < cutoff]
        for ip in stale:
            del self._hits[ip]

    def check(self, request: Request) -> None:
        client_ip = get_client_ip(request)
        now = time.monotonic()
        cutoff = now - self.window_seconds

        with self._lock:
            if now - self._last_sweep >= self._SWEEP_INTERVAL_SECONDS:
                self._sweep(cutoff)
                self._last_sweep = now

            bucket = self._hits.setdefault(client_ip, deque())
            while bucket and bucket[0] < cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                raise HTTPException(
                    status_code=429,
                    detail="Too many requests. Please wait a moment and try again.",
                )
            bucket.append(now)


check_rate_limiter = SlidingWindowRateLimiter(max_requests=60, window_seconds=60)
# One humanize request can make up to eight paid API calls, so it is limited far harder than a check.
humanize_rate_limiter = SlidingWindowRateLimiter(max_requests=6, window_seconds=60)
humanize_hourly_limiter = SlidingWindowRateLimiter(max_requests=40, window_seconds=3600)
visit_rate_limiter = SlidingWindowRateLimiter(max_requests=30, window_seconds=60)
stats_rate_limiter = SlidingWindowRateLimiter(max_requests=20, window_seconds=60)
plagiarism_rate_limiter = SlidingWindowRateLimiter(max_requests=10, window_seconds=60)
contact_rate_limiter = SlidingWindowRateLimiter(max_requests=3, window_seconds=600)


class DailyTokenBudget:
    """Counts tokens spent on the rewriting API today (UTC) so a traffic spike or a script can't run up
    the bill. In memory, so it starts again from zero when the service restarts."""

    def __init__(self) -> None:
        self._lock = Lock()
        self._day = None
        self._used = 0

    def _roll(self) -> None:
        today = datetime.now(timezone.utc).date()
        if today != self._day:
            self._day, self._used = today, 0

    @property
    def used(self) -> int:
        with self._lock:
            self._roll()
            return self._used

    def add(self, tokens: int) -> None:
        with self._lock:
            self._roll()
            self._used += max(0, int(tokens))

    def exhausted(self, cap: int) -> bool:
        return cap > 0 and self.used >= cap

    def reset(self) -> None:
        with self._lock:
            self._day, self._used = None, 0


humanize_budget = DailyTokenBudget()
