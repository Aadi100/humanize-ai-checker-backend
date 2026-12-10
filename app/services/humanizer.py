"""Humanizer: rewrites text with the DeepSeek chat model (server-side API key only)."""

import time
from collections.abc import Awaitable, Callable
from typing import Literal

import httpx
from fastapi import HTTPException

from app.config import get_settings
from app.schemas import CheckResponse
from app.security import validate_api_key
from app.services.checker import HIGH, MEDIUM

Tone = Literal["natural", "casual", "professional", "academic"]
Strength = Literal["light", "medium", "strong"]

REQUEST_TIMEOUT_SECONDS = 120.0
MAX_OUTPUT_TOKENS = 8000  # DeepSeek chat output limit; 15k characters of input is ~4k tokens
MAX_REFINEMENTS = 2          # extra rewrite passes when the detector still flags the result
TIME_BUDGET_SECONDS = 110.0  # stop refining before the reverse proxy's 180 s limit

_TONE_GUIDANCE: dict[Tone, str] = {
    "natural": "clear, everyday writing, the way a thoughtful person would write it themselves",
    "casual": "relaxed and conversational, with contractions and simple words",
    "professional": "polished, direct workplace writing without buzzwords or filler",
    "academic": "precise, formal academic prose; no contractions, no slang",
}

_STRENGTH_GUIDANCE: dict[Strength, str] = {
    "light": "Make light edits: fix stiff or repetitive phrasing and keep most of the original wording.",
    "medium": (
        "Rewrite every sentence in your own words. Change how sentences open, merge some and split others, "
        "and reorder clauses inside each paragraph. Keep the same order of ideas between paragraphs."
    ),
    "strong": (
        "Rewrite from scratch, the way the person behind this text would tell it out loud. Restructure "
        "sentences and reorder details inside each paragraph; change how each sentence starts; keep every idea."
    ),
}

_TEMPERATURE: dict[Strength, float] = {"light": 0.5, "medium": 0.8, "strong": 1.0}


def is_humanizer_enabled() -> bool:
    return bool(get_settings().deepseek_api_key.get_secret_value().strip())


def _system_prompt(tone: Tone, strength: Strength) -> str:
    return (
        "You are a skilled human editor. Rewrite the user's text so it reads as natural, specific, "
        "human writing.\n"
        f"Tone: {_TONE_GUIDANCE[tone]}.\n"
        f"{_STRENGTH_GUIDANCE[strength]}\n"
        "Rules:\n"
        "- Keep every fact, name, number, date, quotation and citation exactly as given. Do not add new "
        "facts, examples or claims, and do not remove information.\n"
        "- Keep the same language as the input, the same paragraph breaks, and any list or heading structure.\n"
        "- Vary the rhythm the way someone talking does: mostly medium and long sentences that flow and "
        "join with 'and', 'but' or a comma, with a short sentence now and then. Use at most one or two "
        "fragments per paragraph and never several short sentences in a row. Prefer plain, concrete words "
        "over generic filler, stock transitions and inflated vocabulary.\n"
        "- Avoid habits that mark machine writing: em dashes, 'not X but Y' contrasts, tidy lists of three, "
        "balanced paired clauses, and a neat summing-up line at the end of a paragraph. Say the same thing "
        "more plainly instead.\n"
        "- Write in the same person and point of view as the original.\n"
        "- Output only the rewritten text, with no introduction, notes, quotation marks or markdown fences."
    )


async def _chat(messages: list[dict], temperature: float) -> tuple[str, str | None]:
    settings = get_settings()
    api_key = validate_api_key(settings.deepseek_api_key.get_secret_value())
    if not api_key:
        raise HTTPException(status_code=503, detail="The humanizer isn't enabled on this server yet.")

    payload = {
        "model": settings.deepseek_model,
        "temperature": temperature,
        "max_tokens": MAX_OUTPUT_TOKENS,
        "messages": messages,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}

    try:
        async with httpx.AsyncClient(timeout=REQUEST_TIMEOUT_SECONDS, follow_redirects=False) as client:
            response = await client.post(f"{settings.deepseek_base_url}/chat/completions", json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="The rewrite took too long. Please try a shorter text.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Couldn't reach the rewriting service. Please try again.") from exc

    if response.status_code in (401, 403):
        raise HTTPException(status_code=502, detail="The rewriting service rejected the server's API key.")
    if response.status_code == 402:
        raise HTTPException(status_code=503, detail="The rewriting service is out of credit. Please try again later.")
    if response.status_code == 429:
        raise HTTPException(status_code=429, detail="The rewriting service is busy. Please wait a moment and retry.")
    if response.status_code >= 400:
        raise HTTPException(status_code=502, detail=f"The rewriting service returned an error (HTTP {response.status_code}).")

    try:
        data = response.json()
        choice = data["choices"][0]
        content = choice["message"]["content"].strip()
    except (ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        raise HTTPException(status_code=502, detail="The rewriting service sent an unexpected response.") from exc

    if not content:
        raise HTTPException(status_code=502, detail="The rewriting service returned an empty result.")
    return content, choice.get("finish_reason")


def _refinement_message(original: str, previous: str, check: CheckResponse) -> str:
    flagged = [s.text for s in check.sentences if s.ai_score >= HIGH][:8] or [
        s.text for s in check.sentences if s.ai_score >= MEDIUM
    ][:8]
    flagged_block = "\n".join(f"- {t}" for t in flagged)
    return (
        f"An AI-writing detector still rates the previous rewrite {check.overall_score:.0f}% AI-like. "
        "Passages it flagged most:\n"
        f"{flagged_block}\n\n"
        "Rewrite the ORIGINAL text again, changing the wording, sentence structure and rhythm much more "
        "than before, especially in the flagged passages. Make the sentence lengths uneven, drop tidy "
        "parallel phrasing, and say things the plain way a person would. Let sentences flow and connect "
        "rather than chopping them into short fragments. Keep every fact and idea.\n\n"
        f"ORIGINAL:\n{original}\n\nPREVIOUS REWRITE (do not reuse its phrasing):\n{previous}"
    )


async def humanize(text: str, tone: Tone, strength: Strength) -> tuple[str, list[str]]:
    """One rewrite pass."""
    settings = get_settings()
    content, finish = await _chat(
        [
            {"role": "system", "content": _system_prompt(tone, strength)},
            {"role": "user", "content": text},
        ],
        _TEMPERATURE[strength],
    )
    notes = [f"Rewritten by DeepSeek ({settings.deepseek_model}) in a {tone} tone at {strength} strength."]
    if finish == "length":
        notes.append("The text was too long to rewrite completely; the end may be missing.")
    return content, notes


async def humanize_until_clear(
    text: str,
    tone: Tone,
    strength: Strength,
    analyze: Callable[[str], Awaitable[CheckResponse]],
) -> tuple[str, list[str], CheckResponse]:
    """Rewrite, score the result with the detector, and rewrite again (up to MAX_REFINEMENTS times)
    while it still reads as AI. The lowest-scoring version wins, so extra passes never make it worse."""
    started = time.monotonic()
    best_text, notes = await humanize(text, tone, strength)
    best_check = await analyze(best_text)
    first_score = best_check.overall_score
    passes = 1

    while best_check.overall_score >= MEDIUM and passes <= MAX_REFINEMENTS:
        if time.monotonic() - started > TIME_BUDGET_SECONDS:
            break
        try:
            candidate, finish = await _chat(
                [
                    {"role": "system", "content": _system_prompt(tone, "strong")},
                    {"role": "user", "content": _refinement_message(text, best_text, best_check)},
                ],
                _TEMPERATURE["strong"],
            )
        except HTTPException:
            break  # keep the best version so far
        passes += 1
        if finish == "length":
            continue  # truncated: never prefer an incomplete rewrite
        candidate_check = await analyze(candidate)
        if candidate_check.overall_score < best_check.overall_score:
            best_text, best_check = candidate, candidate_check

    if passes > 1:
        notes.append(
            f"Re-checked with the detector and rewrote {passes - 1} more time{'s' if passes > 2 else ''}: "
            f"{first_score:.0f}% → {best_check.overall_score:.0f}% AI."
        )
    return best_text, notes, best_check
