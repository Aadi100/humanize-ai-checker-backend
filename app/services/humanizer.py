"""Humanizer: rewrites text with the DeepSeek chat model (server-side API key only)."""

from typing import Literal

import httpx
from fastapi import HTTPException

from app.config import get_settings
from app.security import validate_api_key

Tone = Literal["natural", "casual", "professional", "academic"]
Strength = Literal["light", "medium", "strong"]

REQUEST_TIMEOUT_SECONDS = 120.0
MAX_OUTPUT_TOKENS = 8000  # DeepSeek chat output limit; 15k characters of input is ~4k tokens

_TONE_GUIDANCE: dict[Tone, str] = {
    "natural": "clear, everyday writing, the way a thoughtful person would write it themselves",
    "casual": "relaxed and conversational, with contractions and simple words",
    "professional": "polished, direct workplace writing without buzzwords or filler",
    "academic": "precise, formal academic prose; no contractions, no slang",
}

_STRENGTH_GUIDANCE: dict[Strength, str] = {
    "light": "Make light edits: fix stiff or repetitive phrasing and keep most of the original wording.",
    "medium": "Rewrite sentences in your own words, vary their length and structure, and keep the same order of ideas.",
    "strong": "Rewrite freely: restructure sentences and paragraphs for a natural voice, while keeping every idea.",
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
        "- Mix shorter and longer sentences. Prefer plain, concrete words over generic filler, stock "
        "transitions and inflated vocabulary.\n"
        "- Write in the same person and point of view as the original.\n"
        "- Output only the rewritten text, with no introduction, notes, quotation marks or markdown fences."
    )


async def humanize(text: str, tone: Tone, strength: Strength) -> tuple[str, list[str]]:
    settings = get_settings()
    api_key = validate_api_key(settings.deepseek_api_key.get_secret_value())
    if not api_key:
        raise HTTPException(status_code=503, detail="The humanizer isn't enabled on this server yet.")

    payload = {
        "model": settings.deepseek_model,
        "temperature": _TEMPERATURE[strength],
        "max_tokens": MAX_OUTPUT_TOKENS,
        "messages": [
            {"role": "system", "content": _system_prompt(tone, strength)},
            {"role": "user", "content": text},
        ],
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

    notes = [f"Rewritten by DeepSeek ({settings.deepseek_model}) in a {tone} tone at {strength} strength."]
    if choice.get("finish_reason") == "length":
        notes.append("The text was too long to rewrite completely; the end may be missing.")
    return content, notes
