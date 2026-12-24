"""Humanizer: rewrites text with the DeepSeek chat model (server-side API key only).

How a rewrite is produced:
1. Several candidate rewrites are generated in parallel, each in a different writing voice.
   The original text is checked at the same time, while the model is writing.
2. Each candidate is scored by the AI detector the moment it arrives (headline score only; the
   per-sentence view is built for the winner alone). The winner is the lowest score after a small
   penalty for choppy writing (too many fragments), so the result stays readable. As soon as a
   candidate is clearly good (EARLY_ACCEPT_SCORE) the remaining ones are cancelled.
3. If the winner still reads as AI, only its flagged passages are rewritten again (up to
   MAX_REFINEMENTS times) while the passages that already pass are kept word for word.

`emit(stage, **info)` reports progress (stage names are listed where they are emitted) so the
page can show exactly what is happening.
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
from app.services.checker import HIGH, MEDIUM, MIN_PASSAGE_WORDS

Tone = Literal["natural", "casual", "professional", "academic"]
Strength = Literal["light", "medium", "strong"]

REQUEST_TIMEOUT_SECONDS = 120.0
MAX_OUTPUT_TOKENS = 8000  # DeepSeek chat output limit; 15k characters of input is ~4k tokens
MAX_REFINEMENTS = 2          # targeted passes while the best candidate scores above TARGET_SCORE
SECOND_WAVE_BEFORE = 55.0    # a second batch of voices is written only if the first batch ended in time
TARGET_SCORE = 30.0          # keep refining until the detector score falls below this (or passes run out)
EARLY_ACCEPT_SCORE = 20.0    # a candidate ranked at or below this is accepted without waiting for the rest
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


# A second batch, written from the original text, used only when none of the first three came out
# clearly human. Refining a draft that already reads as machine-made keeps its structure, so fresh
# drafts from the source in new voices are a better use of the remaining time than another polish.
_VOICES_SECOND_WAVE: list[tuple[str, str]] = [
    (
        "blunt",
        "Voice: blunt and economical, like someone dictating a quick note. Cut every framing phrase, name "
        "the thing straight away, and let sentence lengths jump: a long one that carries several details, "
        "then a short one. Use contractions where the tone allows.",
    ),
    (
        "storyteller",
        "Voice: tell it as a sequence of concrete moments, in the order a person would remember them. "
        "Begin sentences with the person, place or object rather than the idea. Skip generalisations; "
        "keep every fact but let one or two sentences wander before they land.",
    ),
    (
        "conversational",
        "Voice: answer as if explaining it across a table. Ask one short question and answer it, use "
        "'you' or 'we' if the original allows it, and break one long sentence into two. Keep it "
        "unpolished: no slogans, no balanced phrases.",
    ),
]


@dataclass
class TokenUsage:
    """DeepSeek tokens spent on one humanize request, summed over every API call it made."""

    tokens_in: int = 0
    tokens_out: int = 0
    api_calls: int = 0
    tokens_cached: int = 0  # part of tokens_in the API served from its prompt cache (billed far lower)

    def add(self, usage: dict | None) -> None:
        self.api_calls += 1
        if isinstance(usage, dict):
            self.tokens_in += int(usage.get("prompt_tokens") or 0)
            self.tokens_out += int(usage.get("completion_tokens") or 0)
            self.tokens_cached += int(usage.get("prompt_cache_hit_tokens") or 0)


def is_humanizer_enabled() -> bool:
    return bool(get_settings().deepseek_api_key.get_secret_value().strip())


def _system_prompt(tone: Tone, strength: Strength, voice: str = "") -> str:
    # The rules come first and never change, so every call shares the same opening text and the API
    # can reuse it from its prompt cache; tone, strength and voice (which differ) come last.
    return (
        "You are a skilled human editor. Rewrite the user's text so it reads as natural, specific, "
        "human writing.\n"
        "Rules:\n"
        "- Keep every fact, name, number, date, quotation and citation exactly as given. Do not add new "
        "facts, examples or claims, and do not remove information.\n"
        "- Keep the input's language, paragraph breaks, and any list or heading structure.\n"
        "- Vary sentence length a lot: some of 4 to 7 words, some over 25, and never three sentences in "
        "a row of similar length or long comma-joined strings. Whole sentences are the norm; a fragment "
        "only now and then.\n"
        "- Prefer plain, concrete words to generic filler, stock transitions and inflated vocabulary. "
        "Use the ordinary word, not the elegant one.\n"
        "- Avoid habits that mark machine writing: em dashes, semicolons, 'not X but Y' contrasts, tidy "
        "lists of three, balanced paired clauses, and a neat summing-up line closing a paragraph. If the "
        "original ends on a moral or takeaway, keep the idea but state it flatly, without a flourish.\n"
        "- Do not repeat a distinctive word or phrase within one sentence or in two neighbouring "
        "sentences.\n"
        "- When the original lists several items or measures, keep them all but spread them across "
        "sentences instead of one neat series.\n"
        "- Write in the same person and point of view as the original.\n"
        f"Tone: {_TONE_GUIDANCE[tone]}.\n"
        f"{_STRENGTH_GUIDANCE[strength]}\n"
        + (f"{voice}\n" if voice else "")
        + "Output only the rewritten text: no introduction, notes, quotation marks or markdown fences."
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
    head = (
        f"An AI-writing detector rates this draft {check.overall_score:.0f}% AI-like. Rewrite it, changing "
        "wording, sentence boundaries and rhythm thoroughly: split or merge sentences, start them "
        "differently, put the detail before the point, and make neighbouring sentence lengths uneven. "
        "Keep every fact and idea. Output the whole draft with the changes applied."
    )
    if sum(len(t) for t in flagged) >= 0.7 * len(draft):
        # Nearly everything is flagged, so listing the passages would just send the draft twice.
        return f"{head}\n\nDRAFT:\n{draft}"
    flagged_block = "\n".join(f"- {t}" for t in flagged)
    return (
        head.replace("Rewrite it,", "Rewrite ONLY the flagged passages below,")
        + " Leave every other sentence exactly as it is."
        + f"\n\nFLAGGED PASSAGES:\n{flagged_block}\n\nDRAFT:\n{draft}"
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


Emit = Callable[..., None]


def _no_emit(_stage: str, **_info) -> None:
    return None


async def _cancel_all(tasks) -> None:
    """Cancel tasks and wait until they have really stopped (their HTTP requests are closed)."""
    tasks = [t for t in tasks if not t.done()]
    for task in tasks:
        task.cancel()
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)


async def humanize_until_clear(
    text: str,
    tone: Tone,
    strength: Strength,
    analyze: Callable[..., Awaitable[CheckResponse]],
    quick_score: Callable[..., Awaitable[float]],
    emit: Emit | None = None,
) -> tuple[str, list[str], CheckResponse, CheckResponse, TokenUsage]:
    """Write candidate rewrites in different voices, keep the one the detector rates lowest (after a
    readability penalty), then refine its flagged passages while the score stays high.

    `analyze` is the full check (headline score plus per-sentence view); `quick_score` is the
    headline score alone, which is all that is needed to rank a candidate. Both accept
    `background=True` for work nobody is waiting on yet. Returns the text, notes,
    the check of the original, the check of the result, and the total DeepSeek token usage
    (calls cancelled before they finished are not counted)."""
    emit = emit or _no_emit
    started = time.monotonic()
    usage = TokenUsage()

    async def check_original() -> CheckResponse:
        # Headline first, per-sentence view second, both as background work: the detector serves
        # one batch at a time and a rewrite that has just arrived must not wait behind this.
        emit("original_scored", score=await quick_score(text, background=True))
        # The headline is already cached; this adds the passages. Nothing waits for it until the
        # end, so it gives way to scoring the rewrites.
        return await analyze(text, background=True)

    # The original is checked while DeepSeek is writing, so it costs no extra waiting.
    before_task = asyncio.create_task(check_original())
    live: set[asyncio.Task] = set()  # every writer still running, so any exit path can stop them
    complete: list[tuple[float, float, str, str]] = []  # (rank, headline score, voice, text)
    truncated: list[tuple[str, str]] = []  # candidates cut off by the length limit
    errors: list[Exception] = []
    counts = {"written": 0, "total": 0, "skipped": 0}
    best_rank = [float("inf")]  # best ranking score seen so far, for the early preview

    def preview(content: str, rank: float, overall: float, voice: str) -> None:
        """Let the page show the best version as soon as there is one, while the rest still runs."""
        if rank < best_rank[0]:
            best_rank[0] = rank
            emit("preview", text=content, score=overall, voice=voice)

    async def write_wave(voices: list[tuple[str, str]]) -> bool:
        """Write one candidate per voice in parallel and score each as it arrives. Returns True when
        one was good enough (EARLY_ACCEPT_SCORE) that the rest were cancelled."""
        writers = {
            asyncio.create_task(humanize(text, tone, strength, voice, usage)): name for name, voice in voices
        }
        order = list(writers)  # voice order, so candidates that finish together are handled the same way every time
        pending = set(writers)
        live.update(pending)
        counts["total"] += len(voices)
        early = False
        while pending and not early:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            live.difference_update(done)
            for task in sorted(done, key=order.index):
                name = writers[task]
                try:
                    content, finish = task.result()
                except Exception as exc:  # one failed voice never fails the request
                    errors.append(exc)
                    emit("candidate_failed", voice=name)
                    continue
                counts["written"] += 1
                emit("candidate_written", done=counts["written"], total=counts["total"])
                if finish == "length":
                    truncated.append((name, content))
                    continue
                overall = await quick_score(content)
                rank = overall + choppiness_penalty(content)
                complete.append((rank, overall, name, content))
                emit("candidate_scored", done=len(complete), total=counts["total"], score=overall)
                preview(content, rank, overall, name)
                if rank <= EARLY_ACCEPT_SCORE:
                    early = True
                    break
        counts["skipped"] += len(pending)  # versions still being written when one was clearly good enough
        await _cancel_all(pending)
        live.difference_update(pending)
        return early

    try:
        emit("writing", total=len(_VOICES))
        early = await write_wave(_VOICES)
        if (
            not early
            and complete
            and min(c[0] for c in complete) >= TARGET_SCORE
            and time.monotonic() - started < SECOND_WAVE_BEFORE
        ):
            emit("writing_more", total=counts["total"] + len(_VOICES_SECOND_WAVE))
            await write_wave(_VOICES_SECOND_WAVE)
        skipped = counts["skipped"]

        # A truncated candidate is only used when every candidate was truncated.
        truncated_only = not complete and bool(truncated)
        if truncated_only:
            for name, content in truncated:
                overall = await quick_score(content)
                complete.append((overall + choppiness_penalty(content), overall, name, content))
        if not complete:
            raise errors[0]

        _, best_overall, best_name, best_text = min(complete, key=lambda c: c[0])
        emit("picked", voice=best_name, score=best_overall, tried=len(complete), total=counts["total"], skipped=skipped)

        emit("analyzing_winner")
        best_check = await analyze(best_text)  # reuses the cached headline score; adds the passages
        before_check = await before_task

        first_score = best_check.overall_score
        refinements = 0
        # A draft under two passages long is one passage to the detector, so "refine the flagged
        # passages" would only be another full rewrite of a draft that is already the best of six.
        refinable = len(text.split()) >= 2 * MIN_PASSAGE_WORDS
        while refinable and best_check.overall_score >= TARGET_SCORE and refinements < MAX_REFINEMENTS:
            if time.monotonic() - started > TIME_BUDGET_SECONDS:
                break
            emit("refining", round=refinements + 1, of=MAX_REFINEMENTS, score=best_check.overall_score)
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
                emit("refined", round=refinements, score=best_check.overall_score, kept=False)
                continue  # never prefer an incomplete rewrite
            refined_overall = await quick_score(refined)
            kept = refined_overall + choppiness_penalty(refined) < _ranking_score(best_check, best_text)
            if kept:
                best_text, best_check = refined, await analyze(refined)
                preview(best_text, _ranking_score(best_check, best_text), best_check.overall_score, "refined")
            emit("refined", round=refinements, score=refined_overall, kept=kept)
    except BaseException:
        await _cancel_all([*live, before_task])
        raise

    notes = [
        f"Rewritten in a {tone} tone at {strength} strength: "
        f"{len(complete)} version{'s' if len(complete) > 1 else ''} tried, '{best_name}' voice kept."
    ]
    if refinements:
        notes.append(
            f"Flagged passages rewritten {refinements} more time{'s' if refinements > 1 else ''}: "
            f"{first_score:.0f}% → {best_check.overall_score:.0f}% AI."
        )
    if truncated_only:
        notes.append("The text was too long to rewrite completely; the end may be missing.")
    return best_text, notes, before_check, best_check, usage
