"""Humanizer: rewrites text with the DeepSeek chat model (server-side API key only).

How a rewrite is produced:
1. Several candidate rewrites are generated in parallel, each in a different writing voice.
2. Every candidate is scored by the AI detector. The winner is the lowest score after a small
   penalty for choppy writing (too many fragments), so the result stays readable.
3. If the winner still reads as AI, only its flagged passages are rewritten again (up to
   MAX_REFINEMENTS times) while the passages that already pass are kept word for word.
"""

import asyncio
import re
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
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
MAX_REFINEMENTS = 3          # targeted passes while the best candidate scores above TARGET_SCORE
TARGET_SCORE = 30.0          # keep refining until the detector score falls below this (or passes run out)
TIME_BUDGET_SECONDS = 110.0  # stop refining before the reverse proxy's 180 s limit
FRAGMENT_WORDS = 5           # sentences this short count as fragments for the readability penalty
FRAGMENT_ALLOWANCE = 0.25    # share of fragments tolerated before the penalty starts

_TONE_GUIDANCE: dict[Tone, str] = {
    "natural": "clear, everyday writing, the way a thoughtful person would write it themselves",
    "casual": "relaxed and conversational, with contractions and simple words",
    "professional": "polished, direct workplace writing without buzzwords or filler",
    "academic": "precise, formal academic prose; no contractions, no slang",
}

_STRENGTH_GUIDANCE: dict[Strength, str] = {
    "light": (
        "Make light edits: keep most of the original wording, but fix stiff or repetitive phrasing and "
        "change the rhythm where sentences run at the same length."
    ),
    "medium": (
        "Rewrite every sentence in your own words. Change how sentences open, merge some and split others, "
        "and reorder clauses inside each paragraph. Keep the same order of ideas between paragraphs."
    ),
    "strong": (
        "Rewrite from scratch, the way the person behind this text would tell it out loud. Restructure "
        "sentences and reorder details inside each paragraph; change how each sentence starts; keep every idea."
    ),
}

_TEMPERATURE: dict[Strength, float] = {"light": 0.6, "medium": 0.9, "strong": 1.1}

# Each candidate is written in a different voice. Scores differ a lot between voices for the same
# text, so trying several and keeping the best beats any single prompt.
_VOICES: list[tuple[str, str]] = [
    (
        "spoken",
        "Voice: tell it the way the author would say it to a friend. Start some sentences with 'And', "
        "'But' or 'So'. Let a thought run on with 'and' once in a while, then stop short with a "
        "sentence of a few words. Put the detail first and the point after it.",
    ),
    (
        "plain",
        "Voice: plain and direct. Mostly medium-length sentences of 10 to 18 words, no two neighbouring "
        "sentences of similar length, and about one sentence in five under six words. Lead with the "
        "concrete thing that happened, not with a framing phrase.",
    ),
    (
        "reflective",
        "Voice: first-person and a little uneven, like a journal entry. Allow a hedge or an aside such as "
        "'I think', 'honestly' or 'for whatever reason', put one clause in parentheses, and let one "
        "sentence correct or qualify the one before it.",
    ),
]


@dataclass
class TokenUsage:
    """DeepSeek tokens spent on one humanize request, summed over every API call it made."""

    tokens_in: int = 0
    tokens_out: int = 0
    api_calls: int = 0

    def add(self, usage: dict | None) -> None:
        self.api_calls += 1
        if isinstance(usage, dict):
            self.tokens_in += int(usage.get("prompt_tokens") or 0)
            self.tokens_out += int(usage.get("completion_tokens") or 0)


def is_humanizer_enabled() -> bool:
    return bool(get_settings().deepseek_api_key.get_secret_value().strip())


def _system_prompt(tone: Tone, strength: Strength, voice: str = "") -> str:
    return (
        "You are a skilled human editor. Rewrite the user's text so it reads as natural, specific, "
        "human writing.\n"
        f"Tone: {_TONE_GUIDANCE[tone]}.\n"
        f"{_STRENGTH_GUIDANCE[strength]}\n"
        + (f"{voice}\n" if voice else "")
        + "Rules:\n"
        "- Keep every fact, name, number, date, quotation and citation exactly as given. Do not add new "
        "facts, examples or claims, and do not remove information.\n"
        "- Keep the same language as the input, the same paragraph breaks, and any list or heading structure.\n"
        "- Sentence length must vary a lot: some sentences of 4 to 7 words, some over 25. Never write "
        "three sentences in a row of similar length, and never string long comma-joined sentences together. "
        "Keep whole sentences the norm; use a fragment only now and then.\n"
        "- Prefer plain, concrete words over generic filler, stock transitions and inflated vocabulary. "
        "Use the ordinary word, not the elegant one.\n"
        "- Avoid habits that mark machine writing: em dashes, semicolons, 'not X but Y' contrasts, tidy "
        "lists of three, balanced paired clauses, and a neat summing-up line at the end of a paragraph. "
        "If the original ends on a moral or takeaway, keep the idea but state it flatly, without a flourish.\n"
        "- Do not repeat a distinctive word or phrase within one sentence or in two neighbouring sentences; "
        "use a different word or restructure.\n"
        "- When the original lists several items or measures, keep them all but do not present them as one "
        "neat series; spread them across the sentence or into two sentences the way a person explaining "
        "would.\n"
        "- Write in the same person and point of view as the original.\n"
        "- Output only the rewritten text, with no introduction, notes, quotation marks or markdown fences."
    )


async def _chat(messages: list[dict], temperature: float, usage: TokenUsage) -> tuple[str, str | None]:
    """One chat completion. Token usage from the response is added to `usage`."""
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
    usage.add(data.get("usage") if isinstance(data, dict) else None)

    if not content:
        raise HTTPException(status_code=502, detail="The rewriting service returned an empty result.")
    return content, choice.get("finish_reason")


_SENTENCE_END_RE = re.compile(r"(?<=[.!?])\s+")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


def choppiness_penalty(text: str) -> float:
    """Score points added for text made of too many fragments, so a choppy candidate only wins
    when it beats the others by a clear margin."""
    sentences = [s for s in _SENTENCE_END_RE.split(text) if _WORD_RE.search(s)]
    if len(sentences) < 4:
        return 0.0
    fragments = sum(1 for s in sentences if len(_WORD_RE.findall(s)) < FRAGMENT_WORDS)
    share = fragments / len(sentences)
    return max(0.0, share - FRAGMENT_ALLOWANCE) * 100.0


def _ranking_score(check: CheckResponse, text: str) -> float:
    return check.overall_score + choppiness_penalty(text)


def _refinement_message(draft: str, check: CheckResponse) -> str:
    flagged = [s.text for s in check.sentences if s.ai_score >= HIGH][:10] or [
        s.text for s in check.sentences if s.ai_score >= MEDIUM
    ][:10]
    flagged_block = "\n".join(f"- {t}" for t in flagged)
    return (
        f"An AI-writing detector rates this draft {check.overall_score:.0f}% AI-like. The passages it "
        "flags are listed below. Rewrite ONLY those passages, changing their wording, sentence boundaries "
        "and rhythm thoroughly: split or merge them, start them differently, put the detail before the "
        "point, and make neighbouring sentence lengths uneven. Leave every other sentence of the draft "
        "exactly as it is. Keep every fact and idea. Output the whole draft with the changes applied.\n\n"
        f"FLAGGED PASSAGES:\n{flagged_block}\n\nDRAFT:\n{draft}"
    )


async def humanize(
    text: str, tone: Tone, strength: Strength, voice: str = "", usage: TokenUsage | None = None
) -> tuple[str, str | None]:
    """One rewrite pass; returns the text and the API's finish reason."""
    return await _chat(
        [
            {"role": "system", "content": _system_prompt(tone, strength, voice)},
            {"role": "user", "content": text},
        ],
        _TEMPERATURE[strength],
        usage if usage is not None else TokenUsage(),
    )


async def humanize_until_clear(
    text: str,
    tone: Tone,
    strength: Strength,
    analyze: Callable[[str], Awaitable[CheckResponse]],
) -> tuple[str, list[str], CheckResponse, TokenUsage]:
    """Generate candidate rewrites in different voices, keep the one the detector rates lowest (after
    a readability penalty), then refine its flagged passages while the score stays high.
    Returns the text, notes, its detector check and the total DeepSeek token usage."""
    settings = get_settings()
    started = time.monotonic()
    usage = TokenUsage()

    results = await asyncio.gather(
        *(humanize(text, tone, strength, voice, usage) for _, voice in _VOICES), return_exceptions=True
    )
    candidates: list[tuple[str, str, str | None]] = [
        (name, r[0], r[1]) for (name, _), r in zip(_VOICES, results) if not isinstance(r, BaseException)
    ]
    if not candidates:
        first_error = next(r for r in results if isinstance(r, BaseException))
        raise first_error

    # A truncated candidate is only used when every candidate was truncated.
    complete = [c for c in candidates if c[2] != "length"]
    pool = complete or candidates
    truncated = not complete

    best_name, best_text, best_check, best_rank = "", "", None, float("inf")
    for name, candidate, _ in pool:
        check = await analyze(candidate)
        rank = _ranking_score(check, candidate)
        if rank < best_rank:
            best_name, best_text, best_check, best_rank = name, candidate, check, rank
    assert best_check is not None
    first_score = best_check.overall_score

    refinements = 0
    while best_check.overall_score >= TARGET_SCORE and refinements < MAX_REFINEMENTS:
        if time.monotonic() - started > TIME_BUDGET_SECONDS:
            break
        try:
            refined, finish = await _chat(
                [
                    {"role": "system", "content": _system_prompt(tone, "strong")},
                    {"role": "user", "content": _refinement_message(best_text, best_check)},
                ],
                _TEMPERATURE["strong"],
                usage,
            )
        except HTTPException:
            break  # keep the best version so far
        refinements += 1
        if finish == "length":
            continue  # never prefer an incomplete rewrite
        refined_check = await analyze(refined)
        if _ranking_score(refined_check, refined) < _ranking_score(best_check, best_text):
            best_text, best_check = refined, refined_check

    notes = [
        f"Rewritten by DeepSeek ({settings.deepseek_model}) in a {tone} tone at {strength} strength: "
        f"{len(pool)} version{'s' if len(pool) > 1 else ''} tried, '{best_name}' voice kept."
    ]
    if refinements:
        notes.append(
            f"Flagged passages rewritten {refinements} more time{'s' if refinements > 1 else ''}: "
            f"{first_score:.0f}% → {best_check.overall_score:.0f}% AI."
        )
    if truncated:
        notes.append("The text was too long to rewrite completely; the end may be missing.")
    return best_text, notes, best_check, usage
