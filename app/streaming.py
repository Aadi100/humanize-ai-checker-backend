"""Newline-delimited JSON streaming, so the page can show what a long request is doing.

A job is an async function that receives `emit(stage, **info)` and returns the final result as a
JSON-ready dict. The response body is one JSON object per line:

    {"type": "progress", "stage": "writing", "total": 3}   zero or more, as the work advances
    {"type": "ping"}                                       keep-alive while nothing new happened
    {"type": "result", "data": {...}}                      the same body the plain endpoint returns
    {"type": "error", "status": 503, "detail": "..."}      instead of a result; same meaning as the
                                                           HTTP status the plain endpoint would use

`emit` may be called from any thread. If the client disconnects, the job is cancelled.
"""

import asyncio
import json
import logging
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from fastapi import HTTPException

from app.services.detector import DetectorUnavailable

logger = logging.getLogger(__name__)

HEARTBEAT_SECONDS = 10.0  # below typical proxy idle timeouts (nginx here: 180 s)

Emit = Callable[..., None]
Job = Callable[[Emit], Awaitable[dict[str, Any]]]

STREAM_HEADERS = {
    "X-Accel-Buffering": "no",  # tell nginx not to hold the stream back
    "Cache-Control": "no-store",
}


def _line(event: dict[str, Any]) -> bytes:
    return (json.dumps(event, separators=(",", ":")) + "\n").encode("utf-8")


async def ndjson_events(job: Job, heartbeat: float = HEARTBEAT_SECONDS) -> AsyncIterator[bytes]:
    loop = asyncio.get_running_loop()
    loop_thread = threading.get_ident()
    queue: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()

    def emit(stage: str, **info: Any) -> None:
        event = {"type": "progress", "stage": stage, **info}
        if threading.get_ident() == loop_thread:
            # Queue it now: deferring it would let the final result overtake it.
            queue.put_nowait(event)
        else:
            # From a worker thread (the detector). Callbacks run in the order they were scheduled,
            # and the worker's own completion is scheduled after its last progress call.
            loop.call_soon_threadsafe(queue.put_nowait, event)

    async def run() -> None:
        try:
            await queue.put({"type": "result", "data": await job(emit)})
        except HTTPException as exc:
            detail = exc.detail if isinstance(exc.detail, str) else "The request could not be completed."
            await queue.put({"type": "error", "status": exc.status_code, "detail": detail})
        except DetectorUnavailable as exc:
            await queue.put({"type": "error", "status": 503, "detail": exc.message})
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("Streaming job failed")
            await queue.put({"type": "error", "status": 500, "detail": "Internal server error."})
        finally:
            await queue.put(None)

    task = asyncio.create_task(run())
    try:
        while True:
            try:
                event = await asyncio.wait_for(queue.get(), timeout=heartbeat)
            except asyncio.TimeoutError:
                yield _line({"type": "ping"})
                continue
            if event is None:
                break
            yield _line(event)
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
