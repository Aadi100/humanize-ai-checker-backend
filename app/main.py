from contextlib import asynccontextmanager
import hmac
import logging
from fastapi import BackgroundTasks, Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from app.config import get_settings
from app.schemas import (
    CapabilitiesResponse,
    CheckRequest,
    CheckResponse,
    ContactRequest,
    ContactResponse,
    HumanizeRequest,
    HumanizeResponse,
    PlagiarismRequest,
    PlagiarismResponse,
    StatsResponse,
    VisitResponse,
)
from app.security import (
    check_rate_limiter,
    contact_rate_limiter,
    get_client_ip,
    humanize_budget,
    humanize_hourly_limiter,
    humanize_rate_limiter,
    plagiarism_rate_limiter,
    stats_rate_limiter,
    visit_rate_limiter,
)
from app.services.analytics import analytics_service
from app.services.checker import analyze_text, overall_score
from app.services.detector import DetectorUnavailable, detector
from app.services.humanizer import humanize_until_clear, is_humanizer_enabled
from app.services.plagiarism import check_plagiarism, is_web_search_enabled
from app.streaming import STREAM_HEADERS, ndjson_events

settings = get_settings()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Show the app's own INFO logs (e.g. the analytics connection result) in the service journal.
    # basicConfig is a no-op when the root logger already has handlers, so this never overrides a
    # logging setup provided by the host.
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("humanizer").setLevel(logging.INFO)
    await analytics_service.connect()
    detector.start_background_load()  # ~1.8 GB model; loads while the server already answers
    try:
        yield
    finally:
        await analytics_service.close()


app = FastAPI(
    title="AI Checker & Text Humanizer API",
    version="2.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.enable_docs else None,
    redoc_url="/redoc" if settings.enable_docs else None,
    openapi_url="/openapi.json" if settings.enable_docs else None,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


@app.middleware("http")
async def add_security_headers(request: Request, call_next):
    response = await call_next(request)
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Permissions-Policy"] = "camera=(), microphone=(), geolocation=()"
    response.headers["Content-Security-Policy"] = "default-src 'none'; frame-ancestors 'none'"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.exception_handler(DetectorUnavailable)
async def detector_unavailable_handler(_request: Request, exc: DetectorUnavailable) -> JSONResponse:
    return JSONResponse(status_code=503, content={"detail": exc.message}, headers={"Retry-After": "30"})


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception) -> JSONResponse:
    return JSONResponse(status_code=500, content={"detail": "Internal server error."})


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/capabilities", response_model=CapabilitiesResponse)
def get_capabilities() -> CapabilitiesResponse:
    return CapabilitiesResponse(
        detector=detector.state,
        humanizer=is_humanizer_enabled(),
        web_search=is_web_search_enabled(),
    )


@app.post("/api/contact", response_model=ContactResponse, dependencies=[Depends(contact_rate_limiter.check)])
async def contact(payload: ContactRequest) -> ContactResponse:
    if payload.website:
        # Honeypot filled in: almost certainly a bot. Pretend success so it doesn't retry.
        return ContactResponse(received=True)
    saved = await analytics_service.save_contact_message(payload.name, payload.email, payload.message)
    if not saved:
        raise HTTPException(
            status_code=503,
            detail="The contact form is temporarily unavailable. Please try again later.",
        )
    return ContactResponse(received=True)


@app.post("/api/visit", response_model=VisitResponse, dependencies=[Depends(visit_rate_limiter.check)])
async def record_visit(request: Request) -> VisitResponse:
    recorded = await analytics_service.record_event("visit", get_client_ip(request))
    return VisitResponse(recorded=recorded)


def _record_check(background: BackgroundTasks, request: Request, result: CheckResponse) -> None:
    # Analytics runs after the response is sent so a slow/unavailable DB never delays users.
    background.add_task(
        analytics_service.record_event,
        "check",
        get_client_ip(request),
        word_count=result.metrics.word_count,
        before_score=result.overall_score,
    )


@app.post("/api/check", response_model=CheckResponse, dependencies=[Depends(check_rate_limiter.check)])
async def check_text(request: Request, payload: CheckRequest, background: BackgroundTasks) -> CheckResponse:
    result = await run_in_threadpool(analyze_text, payload.text)
    _record_check(background, request, result)
    return result


@app.post("/api/check/stream", dependencies=[Depends(check_rate_limiter.check)])
async def check_text_stream(request: Request, payload: CheckRequest, background: BackgroundTasks) -> StreamingResponse:
    """Same check as /api/check, streamed as progress events followed by the result (see app/streaming.py)."""
    detector.assert_ready()  # refuse with a normal HTTP error before the stream starts

    async def job(emit):
        emit("analyzing")
        result = await run_in_threadpool(
            analyze_text, payload.text, lambda done, total: emit("scoring", done=done, total=total)
        )
        _record_check(background, request, result)
        return result.model_dump(mode="json")

    return StreamingResponse(
        ndjson_events(job), media_type="application/x-ndjson", headers=STREAM_HEADERS, background=background
    )


def _require_humanizer() -> None:
    if not is_humanizer_enabled():
        raise HTTPException(status_code=503, detail="The humanizer isn't enabled on this server yet.")
    if humanize_budget.exhausted(get_settings().humanize_daily_token_cap):
        raise HTTPException(
            status_code=503,
            detail="The humanizer has reached its daily limit. Please try again tomorrow.",
        )
    detector.assert_ready()  # don't spend rewrite credit when the result couldn't be checked


async def _run_humanize(
    request: Request, payload: HumanizeRequest, background: BackgroundTasks, emit=None
) -> HumanizeResponse:
    rewritten, notes, before_check, after_check, usage = await humanize_until_clear(
        payload.text,
        tone=payload.tone,
        strength=payload.strength,
        analyze=lambda candidate, background=False: run_in_threadpool(analyze_text, candidate, None, background),
        quick_score=lambda candidate, background=False: run_in_threadpool(overall_score, candidate, None, background),
        emit=emit,
    )
    humanize_budget.add(usage.tokens_in + usage.tokens_out)
    background.add_task(
        analytics_service.record_event,
        "humanize",
        get_client_ip(request),
        mode="deepseek",
        tone=payload.tone,
        strength=payload.strength,
        word_count=before_check.metrics.word_count,
        before_score=before_check.overall_score,
        after_score=after_check.overall_score,
        tokens_in=usage.tokens_in,
        tokens_out=usage.tokens_out,
        api_calls=usage.api_calls,
    )
    return HumanizeResponse(
        humanized_text=rewritten,
        before_check=before_check,
        after_check=after_check,
        notes=notes,
    )


@app.post("/api/humanize", response_model=HumanizeResponse, dependencies=[Depends(humanize_rate_limiter.check), Depends(humanize_hourly_limiter.check)])
async def humanize_text(request: Request, payload: HumanizeRequest, background: BackgroundTasks) -> HumanizeResponse:
    _require_humanizer()
    return await _run_humanize(request, payload, background)


@app.post("/api/humanize/stream", dependencies=[Depends(humanize_rate_limiter.check), Depends(humanize_hourly_limiter.check)])
async def humanize_text_stream(
    request: Request, payload: HumanizeRequest, background: BackgroundTasks
) -> StreamingResponse:
    """Same rewrite as /api/humanize, streamed as progress events followed by the result."""
    _require_humanizer()

    async def job(emit):
        result = await _run_humanize(request, payload, background, emit)
        return result.model_dump(mode="json")

    return StreamingResponse(
        ndjson_events(job), media_type="application/x-ndjson", headers=STREAM_HEADERS, background=background
    )


@app.post(
    "/api/plagiarism",
    response_model=PlagiarismResponse,
    dependencies=[Depends(plagiarism_rate_limiter.check)],
)
async def plagiarism_check(
    request: Request, payload: PlagiarismRequest, background: BackgroundTasks
) -> PlagiarismResponse:
    if not payload.references and not payload.search_web:
        raise HTTPException(
            status_code=400,
            detail="Add at least one reference text or turn on web search to compare against.",
        )
    if not payload.references and payload.search_web and not is_web_search_enabled():
        raise HTTPException(
            status_code=503,
            detail="Web search is not enabled on this server. Paste or upload a reference text instead.",
        )

    result = await check_plagiarism(payload)
    background.add_task(
        analytics_service.record_event,
        "plagiarism",
        get_client_ip(request),
        mode="web" if result.web_search_used else "reference",
        word_count=result.word_count,
        before_score=result.similarity_percent,
    )
    return result


@app.get("/api/stats", response_model=StatsResponse, dependencies=[Depends(stats_rate_limiter.check)])
async def get_stats(
    days: int = Query(default=14, ge=1, le=90),
    x_admin_token: str | None = Header(default=None, alias="X-Admin-Token"),
) -> StatsResponse:
    configured_token = get_settings().admin_stats_token.get_secret_value().strip()
    if not configured_token:
        raise HTTPException(status_code=503, detail="Stats endpoint is not configured on this server.")
    if not x_admin_token or not hmac.compare_digest(x_admin_token.strip(), configured_token):
        raise HTTPException(status_code=401, detail="Unauthorized.")
    return await analytics_service.get_stats(days=days)
