import hashlib
import hmac
import logging
import secrets
import time
from datetime import datetime, timedelta, timezone
from typing import Literal
from fastapi import HTTPException
from fastapi.concurrency import run_in_threadpool
from pymongo import ASCENDING, MongoClient
from pymongo.errors import PyMongoError
from app.config import get_settings
from app.schemas import DailyStatsPoint, StatsResponse

logger = logging.getLogger("humanizer.analytics")

EventType = Literal["visit", "check", "humanize", "plagiarism"]

_EPHEMERAL_SALT = secrets.token_hex(32)
_RECONNECT_BACKOFF_SECONDS = 30.0
EVENTS_COLLECTION = "usage_events"  # shared by every site writing to this database
META_COLLECTION = "app_meta"
CONTACT_COLLECTION = "contact_messages"  # shared too; tagged with site
CONTACT_RETENTION_SECONDS = 365 * 24 * 3600  # MongoDB deletes messages after 12 months


def _hash_visitor(client_ip: str, now: datetime, salt: str | None = None) -> str:
    """Create a non-reversible daily visitor hash so raw IPs are never persisted."""
    settings = get_settings()
    salt = settings.analytics_salt.get_secret_value().strip() or salt or _EPHEMERAL_SALT
    day_bucket = now.strftime("%Y-%m-%d")
    payload = f"{day_bucket}:{client_ip}".encode("utf-8")
    return hmac.new(salt.encode("utf-8"), payload, hashlib.sha256).hexdigest()[:32]


class AnalyticsService:
    """Privacy-safe usage and visitor analytics backed by MongoDB (local or Atlas).

    The database may be shared with other websites. Each event carries a ``site`` field
    (SITE_ID) and every read is filtered by it, so sites never mix each other's numbers.
    """

    def __init__(self) -> None:
        self._site = "humanizer"
        self._client: MongoClient | None = None
        self._collection = None
        self._contacts = None
        self._salt: str | None = None
        self._next_retry_at = 0.0

    def _load_or_create_salt(self, db) -> str | None:
        """Persist a generated salt in MongoDB so visitor hashes stay stable across restarts
        when ANALYTICS_SALT is not configured. Atomic upsert keeps multiple workers in sync."""
        doc = db[META_COLLECTION].find_one_and_update(
            {"_id": f"visitor_salt:{self._site}"},
            {"$setOnInsert": {"value": secrets.token_hex(32)}},
            upsert=True,
            return_document=True,
        )
        value = (doc or {}).get("value")
        return value if isinstance(value, str) and value else None

    def _connect_sync(self) -> None:
        settings = get_settings()
        uri = settings.mongodb_uri.get_secret_value().strip()
        if not uri:
            return
        self._site = settings.site_id
        client = None
        try:
            client = MongoClient(uri, serverSelectionTimeoutMS=2000)
            db = client[settings.mongodb_db_name]
            collection = db[EVENTS_COLLECTION]
            # Site-first compound indexes: each site's queries only scan its own events.
            collection.create_index([("site", ASCENDING), ("created_at", ASCENDING)])
            collection.create_index([("site", ASCENDING), ("event_type", ASCENDING), ("created_at", ASCENDING)])
            collection.create_index([("site", ASCENDING), ("visitor_hash", ASCENDING), ("created_at", ASCENDING)])
            contacts = db[CONTACT_COLLECTION]
            contacts.create_index([("created_at", ASCENDING)], expireAfterSeconds=CONTACT_RETENTION_SECONDS)
            contacts.create_index([("site", ASCENDING), ("created_at", ASCENDING)])
            if not settings.analytics_salt.get_secret_value().strip():
                self._salt = self._load_or_create_salt(db)
            self._client = client
            self._collection = collection
            self._contacts = contacts
            logger.info("Analytics connected to MongoDB database %r as site %r.", settings.mongodb_db_name, self._site)
        except PyMongoError as exc:
            # Keep app functional even if MongoDB is stopped; don't retry on every request.
            # PyMongo error messages name the host but never the password.
            logger.warning(
                "Analytics MongoDB connection failed (%s: %s); analytics are off until the next retry.",
                type(exc).__name__,
                str(exc)[:300],
            )
            if client is not None:
                client.close()
            self._client = None
            self._collection = None
            self._contacts = None
            self._next_retry_at = time.monotonic() + _RECONNECT_BACKOFF_SECONDS

    def _close_sync(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._collection = None
            self._contacts = None

    def _ensure_collection_sync(self):
        if self._collection is None and time.monotonic() >= self._next_retry_at:
            self._connect_sync()
        return self._collection

    def _record_event_sync(
        self,
        event_type: EventType,
        client_ip: str,
        *,
        mode: str | None = None,
        tone: str | None = None,
        strength: str | None = None,
        word_count: int | None = None,
        before_score: float | None = None,
        after_score: float | None = None,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        api_calls: int | None = None,
    ) -> bool:
        collection = self._ensure_collection_sync()
        if collection is None:
            return False

        now = datetime.now(timezone.utc)
        doc = {
            "site": self._site,
            "event_type": event_type,
            "visitor_hash": _hash_visitor(client_ip, now, self._salt),
            "mode": mode,
            "tone": tone,
            "strength": strength,
            "word_count": word_count,
            "before_score": before_score,
            "after_score": after_score,
            # DeepSeek token usage for humanize events (prompt + completion, summed over all calls).
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "api_calls": api_calls,
            "created_at": now,
        }
        try:
            collection.insert_one(doc)
            return True
        except PyMongoError:
            return False

    def _get_stats_sync(self, days: int = 14) -> StatsResponse:
        collection = self._ensure_collection_sync()
        if collection is None:
            raise HTTPException(status_code=503, detail="Analytics database is currently unavailable.")

        now = datetime.now(timezone.utc)
        today_start = now.replace(hour=0, minute=0, second=0, microsecond=0)
        seven_days_ago = today_start - timedelta(days=6)
        series_start = today_start - timedelta(days=max(1, days) - 1)

        site = self._site

        def only_this_site(extra: dict | None = None) -> dict:
            return {"$match": {"site": site, **(extra or {})}}

        try:
            counts_by_type = {
                doc["_id"]: doc["count"]
                for doc in collection.aggregate(
                    [only_this_site(), {"$group": {"_id": "$event_type", "count": {"$sum": 1}}}]
                )
            }

            def count_unique(match: dict) -> int:
                pipeline = [only_this_site(match), {"$group": {"_id": "$visitor_hash"}}, {"$count": "n"}]
                return next(iter(collection.aggregate(pipeline)), {}).get("n", 0)

            unique_total = count_unique({})
            unique_today = count_unique({"created_at": {"$gte": today_start}})
            unique_7d = count_unique({"created_at": {"$gte": seven_days_ago}})

            mode_breakdown: dict[str, int] = {}
            for doc in collection.aggregate(
                [
                    only_this_site({"event_type": "humanize", "mode": {"$ne": None}}),
                    {"$group": {"_id": "$mode", "count": {"$sum": 1}}},
                ]
            ):
                if isinstance(doc["_id"], str):
                    mode_breakdown[doc["_id"]] = doc["count"]

            tokens_in_total = 0
            tokens_out_total = 0
            for doc in collection.aggregate(
                [
                    only_this_site({"event_type": "humanize"}),
                    {
                        "$group": {
                            "_id": None,
                            "tokens_in": {"$sum": {"$ifNull": ["$tokens_in", 0]}},
                            "tokens_out": {"$sum": {"$ifNull": ["$tokens_out", 0]}},
                        }
                    },
                ]
            ):
                tokens_in_total = int(doc.get("tokens_in") or 0)
                tokens_out_total = int(doc.get("tokens_out") or 0)

            avg_reduction: float | None = None
            for doc in collection.aggregate(
                [
                    only_this_site(
                        {
                            "event_type": "humanize",
                            "before_score": {"$ne": None},
                            "after_score": {"$ne": None},
                        }
                    ),
                    {
                        "$group": {
                            "_id": None,
                            "avg_diff": {"$avg": {"$subtract": ["$before_score", "$after_score"]}},
                        }
                    },
                ]
            ):
                if doc.get("avg_diff") is not None:
                    avg_reduction = round(float(doc["avg_diff"]), 1)

            daily_series = [
                DailyStatsPoint(
                    date=doc["_id"],
                    visits=doc["visits"],
                    unique_visitors=len(doc["visitors"]),
                    checks=doc["checks"],
                    humanizes=doc["humanizes"],
                    plagiarism_checks=doc.get("plagiarism_checks", 0),
                    tokens_in=int(doc.get("tokens_in") or 0),
                    tokens_out=int(doc.get("tokens_out") or 0),
                )
                for doc in collection.aggregate(
                    [
                        only_this_site({"created_at": {"$gte": series_start}}),
                        {
                            "$group": {
                                "_id": {"$dateToString": {"format": "%Y-%m-%d", "date": "$created_at"}},
                                "visits": {"$sum": {"$cond": [{"$eq": ["$event_type", "visit"]}, 1, 0]}},
                                "checks": {"$sum": {"$cond": [{"$eq": ["$event_type", "check"]}, 1, 0]}},
                                "humanizes": {"$sum": {"$cond": [{"$eq": ["$event_type", "humanize"]}, 1, 0]}},
                                "plagiarism_checks": {
                                    "$sum": {"$cond": [{"$eq": ["$event_type", "plagiarism"]}, 1, 0]}
                                },
                                "visitors": {"$addToSet": "$visitor_hash"},
                                "tokens_in": {"$sum": {"$ifNull": ["$tokens_in", 0]}},
                                "tokens_out": {"$sum": {"$ifNull": ["$tokens_out", 0]}},
                            }
                        },
                        {"$sort": {"_id": 1}},
                    ]
                )
            ]
        except PyMongoError as exc:
            raise HTTPException(status_code=503, detail="Failed to query analytics database.") from exc

        return StatsResponse(
            total_visits=counts_by_type.get("visit", 0),
            unique_visitors_total=unique_total,
            unique_visitors_today=unique_today,
            unique_visitors_7d=unique_7d,
            total_checks=counts_by_type.get("check", 0),
            total_humanizes=counts_by_type.get("humanize", 0),
            total_plagiarism_checks=counts_by_type.get("plagiarism", 0),
            mode_breakdown=mode_breakdown,
            avg_score_reduction=avg_reduction,
            tokens_in_total=tokens_in_total,
            tokens_out_total=tokens_out_total,
            daily_series=daily_series,
        )

    def _save_contact_sync(self, name: str, email: str, message: str) -> bool:
        if self._ensure_collection_sync() is None or self._contacts is None:
            return False
        try:
            self._contacts.insert_one(
                {
                    "site": self._site,
                    "name": name,
                    "email": email,
                    "message": message,
                    "created_at": datetime.now(timezone.utc),
                }
            )
            return True
        except PyMongoError:
            return False

    async def save_contact_message(self, name: str, email: str, message: str) -> bool:
        """Store a contact-form message (no IP address) so the site owner can read it in MongoDB."""
        return await run_in_threadpool(self._save_contact_sync, name, email, message)

    async def connect(self) -> None:
        await run_in_threadpool(self._connect_sync)

    async def close(self) -> None:
        await run_in_threadpool(self._close_sync)

    async def record_event(
        self,
        event_type: EventType,
        client_ip: str,
        *,
        mode: str | None = None,
        tone: str | None = None,
        strength: str | None = None,
        word_count: int | None = None,
        before_score: float | None = None,
        after_score: float | None = None,
        tokens_in: int | None = None,
        tokens_out: int | None = None,
        api_calls: int | None = None,
    ) -> bool:
        """Persist an anonymous event without storing user text or raw IP addresses."""
        return await run_in_threadpool(
            self._record_event_sync,
            event_type,
            client_ip,
            mode=mode,
            tone=tone,
            strength=strength,
            word_count=word_count,
            before_score=before_score,
            after_score=after_score,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            api_calls=api_calls,
        )

    async def get_stats(self, days: int = 14) -> StatsResponse:
        """Return aggregated visitor and tool usage metrics from MongoDB."""
        return await run_in_threadpool(self._get_stats_sync, days)


analytics_service = AnalyticsService()
