import re
from typing import Literal
import httpx
from fastapi import HTTPException
from app.config import get_settings
from app.security import validate_api_key
from app.services.checker import split_sentences
from app.services.ml_runtime import is_ml_installed, load_hf_paraphraser

Tone = Literal["natural", "casual", "professional", "academic"]
Strength = Literal["light", "medium", "strong"]

_MAX_LOCAL_SENTENCES = 40

# Ordered replacements: longer phrases first so sub-phrases don't shadow them
_PHRASE_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    # Email and letter boilerplate
    ("i hope this email finds you well. ", ""),
    ("i hope this message finds you well. ", ""),
    ("i wanted to reach out regarding", "I'm writing about"),
    ("i wanted to reach out", "I'm writing"),
    ("i would appreciate the opportunity to", "I'd like to"),
    ("at your earliest convenience", "when you have time"),
    ("thank you for your time and consideration", "thanks for your time"),
    ("please don't hesitate to", "feel free to"),
    ("please do not hesitate to", "feel free to"),
    ("i am writing to express my strong interest in", "I'd like to apply for"),
    ("i am confident in my ability to", "I can"),
    ("excited about the opportunity to", "keen to"),
    ("excited to share", "happy to share"),
    ("thrilled to", "happy to"),
    ("it appears that", "it looks like"),
    # Resume boilerplate
    ("results-driven ", ""),
    ("highly motivated ", ""),
    ("a proven track record of", "experience"),
    ("proven track record of", "experience"),
    ("cross-functional teams", "teams from different departments"),
    ("cross-functional", "cross-team"),
    ("detail-oriented", "careful"),
    ("adept at", "good at"),
    ("passionate about", "keen on"),
    ("a passion for", "an interest in"),
    ("spearheaded", "led"),
    ("strong communication skills", "clear communication"),
    ("fostering a culture of", "building a culture of"),
    ("drive business growth", "grow the business"),
    ("continuous learning", "learning"),
    # Generic chatbot phrasing
    ("it is worth noting that ", "note that "),
    ("it's worth noting that ", "note that "),
    ("in the realm of", "in"),
    ("a myriad of", "many"),
    ("a plethora of", "many"),
    ("a wide range of", "many"),
    ("a variety of", "many"),
    ("factors such as", "things like"),
    ("embark on", "start"),
    ("in an era of", "in a time of"),
    ("at the forefront of", "leading"),
    ("harness the power of", "use"),
    ("stands as a", "is a"),
    ("serves as a", "is a"),
    ("for generations to come", "for a long time"),
    ("one of the most significant", "one of the biggest"),
    ("has never been easier", "is easy"),
    ("whether you're a", "if you're a"),
    ("whether you are a", "if you are a"),
    ("key takeaways", "main points"),
    ("deep dive", "close look"),
    ("dive into", "look at"),
    ("cutting-edge", "latest"),
    ("in summary,", "in short,"),
    ("best practices", "good practices"),
    ("high-quality", "solid"),
    ("an actionable", "a practical"),
    ("actionable", "practical"),
    ("in today's fast-paced world, ", ""),
    ("in today's fast-paced world", "today"),
    ("it is important to note that ", "note that "),
    ("it's important to note that ", "keep in mind that "),
    ("plays a crucial role in", "matters a lot for"),
    ("plays a pivotal role in", "is central to"),
    ("navigate the complexities of", "handle"),
    ("ever-evolving landscape", "changing field"),
    ("unlock the potential of", "get more out of"),
    ("a testament to", "clear proof of"),
    ("tapestry of", "mix of"),
    ("in conclusion,", "to wrap up,"),
    ("in order to", "to"),
    ("delve into", "explore"),
    ("delve", "dig"),
    ("furthermore,", "also,"),
    ("moreover,", "plus,"),
    ("additionally,", "on top of that,"),
    ("consequently,", "so,"),
    ("utilize", "use"),
    ("utilization", "use"),
    ("facilitate", "help"),
    ("comprehensive", "thorough"),
    ("multifaceted", "complex"),
    ("paramount", "critical"),
    ("seamlessly", "smoothly"),
    ("seamless", "smooth"),
    ("leveraging", "using"),
    ("leverage", "use"),
    ("foster", "encourage"),
    ("nuanced", "subtle"),
    ("elevate", "improve"),
    ("underscores", "highlights"),
    ("underscore", "highlight"),
    ("game-changer", "major shift"),
    # Overused single words -> plain words with the same part of speech and a/an sound
    ("ensuring", "making sure"),
    ("ensures", "makes sure"),
    ("ensure", "make sure"),
    ("enhancement", "improvement"),
    ("enhancing", "improving"),
    ("enhanced", "improved"),
    ("enhance", "improve"),
    ("optimizing", "improving"),
    ("optimized", "improved"),
    ("optimize", "improve"),
    ("streamlining", "simplifying"),
    ("streamlined", "simplified"),
    ("streamline", "simplify"),
    ("empowering", "helping"),
    ("empowers", "helps"),
    ("empower", "help"),
    ("significantly", "greatly"),
    ("significant", "major"),
    ("transformative", "major"),
    ("crucial", "key"),
    ("vital", "key"),
    ("essential", "important"),
    ("innovative", "original"),
    ("robust", "solid"),
    ("dynamic", "fast-moving"),
    ("holistic", "broad"),
    ("synergy", "teamwork"),
    ("intricate", "involved"),
    ("meticulous", "careful"),
    ("invaluable", "extremely useful"),
    ("profound", "deep"),
    ("landscape", "field"),
    ("various", "different"),
    ("valuable", "useful"),
    ("impactful", "effective"),
    (" — ", ", "),
    ("—", ", "),
)

_CASUAL_CONTRACTIONS: tuple[tuple[str, str], ...] = (
    ("do not", "don't"),
    ("does not", "doesn't"),
    ("did not", "didn't"),
    ("cannot", "can't"),
    ("can not", "can't"),
    ("will not", "won't"),
    ("is not", "isn't"),
    ("are not", "aren't"),
    ("was not", "wasn't"),
    ("were not", "weren't"),
    ("it is", "it's"),
    ("that is", "that's"),
    ("there is", "there's"),
    ("we are", "we're"),
    ("they are", "they're"),
    ("you are", "you're"),
    ("i am", "I'm"),
)


# Contracting "is/am/are" right before punctuation or end of text is ungrammatical
# ("that's what it is." -> "that's what it's."), so those forms need a guard.
_CLAUSE_END_GUARD = r"(?!\s*(?:[.,;:!?)\]\"'”’]|$))"
_GUARDED_CONTRACTIONS = frozenset({"it is", "that is", "there is", "we are", "they are", "you are", "i am"})

_DETERMINERS = frozenset(
    {"the", "a", "an", "our", "your", "their", "its", "his", "her", "my", "more", "less",
     "much", "some", "any", "of", "no", "this", "that", "financial", "enough"}
)
_FOSTER_NOUN_FOLLOWERS = frozenset(
    {"care", "parent", "parents", "home", "homes", "child", "children", "family", "families",
     "mother", "father", "kid", "kids"}
)

# Verb "leverage" takes a direct object ("leverage tools"); the noun is usually followed by a
# preposition or ends the clause ("gained leverage over rivals", "we need leverage.").
_LEVERAGE_NOUN_FOLLOWERS = frozenset(
    {"over", "on", "against", "with", "from", "in", "of", "for", "at", "to", "and", "or",
     "is", "was", "are", "were", "that", "which"}
)

# word -> (skip if previous word in set, skip if next word in set, skip at clause end)
_CONTEXT_GUARDS: dict[str, tuple[frozenset[str], frozenset[str], bool]] = {
    "leverage": (_DETERMINERS, _LEVERAGE_NOUN_FOLLOWERS, True),
    "foster": (frozenset(), _FOSTER_NOUN_FOLLOWERS, False),  # "foster care", "foster parents"
}
_NO_GUARD: tuple[frozenset[str], frozenset[str], bool] = (frozenset(), frozenset(), False)

_PREV_WORD_RE = re.compile(r"([A-Za-z']+)\W*$")
_NEXT_WORD_RE = re.compile(r"^\s*([A-Za-z']+)")
_CLAUSE_END_RE = re.compile(r"^\s*(?:[.,;:!?)\]]|$)")


def _replace_preserve_case(text: str, target: str, replacement: str, guard: str = "") -> str:
    prefix = r"\b" if target and target[0].isalnum() else ""
    suffix = r"\b" if target and target[-1].isalnum() else ""
    pattern = re.compile(rf"{prefix}{re.escape(target)}{suffix}{guard}", re.IGNORECASE)
    skip_prev, skip_next, skip_clause_end = _CONTEXT_GUARDS.get(target, _NO_GUARD)

    def _sub(match: re.Match[str]) -> str:
        matched = match.group(0)
        if skip_prev or skip_next or skip_clause_end:
            before = text[max(0, match.start() - 40):match.start()]
            after = text[match.end():match.end() + 40]
            prev = _PREV_WORD_RE.search(before)
            nxt = _NEXT_WORD_RE.search(after)
            if prev and prev.group(1).lower() in skip_prev:
                return matched
            if nxt and nxt.group(1).lower() in skip_next:
                return matched
            if skip_clause_end and _CLAUSE_END_RE.match(after):
                return matched
        if not replacement:
            return ""
        if matched.isupper() and len(matched) > 1:
            return replacement.upper()
        if matched[0].isupper():
            return replacement[0].upper() + replacement[1:]
        return replacement

    return pattern.sub(_sub, text)


_PARAGRAPH_SPLIT_RE = re.compile(r"(\s*\n\s*)")


def _map_paragraphs(text: str, fn) -> str:
    """Apply fn to each paragraph while keeping the original line/paragraph breaks."""
    parts = _PARAGRAPH_SPLIT_RE.split(text)
    out: list[str] = []
    for idx, part in enumerate(parts):
        if idx % 2 == 1:  # captured separator
            out.append("\n\n" if part.count("\n") >= 2 else "\n")
        elif part.strip():
            out.append(fn(part))
        else:
            out.append(part)
    return "".join(out)


def _vary_paragraph_rhythm(paragraph: str) -> str:
    """Break uniform long compound sentences to improve burstiness (single paragraph)."""
    sentences = split_sentences(paragraph)
    rewritten: list[str] = []
    for sent in sentences:
        words = sent.split()
        if len(words) >= 22 and ", and " in sent:
            left, right = sent.split(", and ", 1)
            right = right.strip()
            if right:
                right = right[0].upper() + right[1:]
                rewritten.append(left.rstrip(".") + ".")
                rewritten.append(right)
                continue
        if len(words) >= 20 and "; " in sent:
            left, right = sent.split("; ", 1)
            right = right.strip()
            if right:
                right = right[0].upper() + right[1:]
                rewritten.append(left.rstrip(".") + ".")
                rewritten.append(right)
                continue
        rewritten.append(sent)
    return " ".join(rewritten)


def _vary_sentence_rhythm(text: str) -> str:
    return _map_paragraphs(text, _vary_paragraph_rhythm)


def humanize_fast(text: str, tone: Tone, strength: Strength) -> tuple[str, list[str]]:
    """Deterministic offline rewriter using phrasing cleanup, contractions, and rhythm variation."""
    output = text.strip()
    notes: list[str] = ["Applied phrasing cleanup and AI-cliché replacement."]

    for target, replacement in _PHRASE_REPLACEMENTS:
        output = _replace_preserve_case(output, target, replacement)

    output = re.sub(r"[ \t]{2,}", " ", output)
    output = re.sub(r"^[ \t]+", "", output, flags=re.MULTILINE)
    output = re.sub(
        r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), output, flags=re.MULTILINE
    )

    if tone in ("natural", "casual") and strength in ("medium", "strong"):
        for formal, contracted in _CASUAL_CONTRACTIONS:
            guard = _CLAUSE_END_GUARD if formal in _GUARDED_CONTRACTIONS else ""
            output = _replace_preserve_case(output, formal, contracted, guard=guard)
        notes.append(f"Applied natural contractions suited for '{tone}' tone.")

    if tone == "casual" and strength == "strong":
        output = _replace_preserve_case(output, "however,", "still,")
        output = _replace_preserve_case(output, "therefore,", "so,")

    if strength in ("medium", "strong"):
        output = _vary_sentence_rhythm(output)
        notes.append("Varied sentence rhythm for more natural pacing.")

    return output.strip(), notes


async def humanize_cloud(
    text: str,
    tone: Tone,
    strength: Strength,
) -> tuple[str, list[str]]:
    """Rewrite text via configured HTTPS Cloud AI endpoint using server-side credentials only."""
    settings = get_settings()
    api_key = validate_api_key(settings.deepseek_api_key.get_secret_value())

    if not api_key:
        raise HTTPException(
            status_code=503,
            detail="Smart AI mode is not enabled on this server. Please use Fast Polish.",
        )

    temperature_map = {"light": 0.45, "medium": 0.72, "strong": 0.92}
    strength_guidance = {
        "light": "Make minimal edits to smooth robotic phrasing while keeping most original wording.",
        "medium": "Rewrite clearly with varied sentence lengths and natural idioms while preserving every fact.",
        "strong": "Substantially restructure sentences for high human burstiness and natural voice, while keeping exact meaning.",
    }
    tone_guidance = {
        "natural": "Clear, authentic, everyday human writing.",
        "casual": "Relaxed, conversational, using natural contractions and simple words.",
        "professional": "Polished, direct workplace prose without corporate buzzwords.",
        "academic": "Scholarly and precise, avoiding repetitive transitions and inflated filler.",
    }

    system_prompt = (
        "You are an expert human editor. Rewrite the user's text so it reads naturally and authentically.\n"
        f"Target tone: {tone} ({tone_guidance[tone]})\n"
        f"Rewrite strength: {strength} ({strength_guidance[strength]})\n"
        "Rules:\n"
        "1. Preserve all facts, names, numbers, and core meaning accurately.\n"
        "2. Vary sentence lengths (mix short and medium/long sentences) to avoid robotic uniformity.\n"
        "3. Eliminate AI clichés (e.g., delve, tapestry, testament, multifaceted, paramount, moreover, furthermore).\n"
        "4. Output ONLY the rewritten text—no preamble, quotes, or explanations."
    )

    url = f"{settings.deepseek_base_url}/chat/completions"
    payload = {
        "model": settings.deepseek_model,
        "temperature": temperature_map[strength],
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": text},
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    try:
        async with httpx.AsyncClient(timeout=45.0, follow_redirects=False) as client:
            response = await client.post(url, json=payload, headers=headers)
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Cloud AI request timed out. Please try again.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Unable to reach the Cloud AI provider.") from exc

    if response.status_code in (401, 403):
        raise HTTPException(status_code=502, detail="Smart AI service authentication failed on the server.")
    if response.status_code == 429:
        raise HTTPException(status_code=429, detail="Cloud AI provider rate limit reached. Please wait and retry.")
    if response.status_code >= 400:
        status_out = 502 if response.status_code >= 500 else 400
        raise HTTPException(status_code=status_out, detail=f"Cloud AI provider returned an error (HTTP {response.status_code}).")

    try:
        data = response.json()
        content = data["choices"][0]["message"]["content"].strip()
    except (ValueError, KeyError, IndexError, TypeError) as exc:
        raise HTTPException(status_code=502, detail="Received an unexpected response from the Cloud AI provider.") from exc

    if not content:
        raise HTTPException(status_code=502, detail="Cloud AI provider returned empty output.")

    notes = [f"Rewritten via Smart AI (Cloud) with '{tone}' tone and '{strength}' strength."]
    return content, notes


def humanize_local(text: str, tone: Tone, strength: Strength) -> tuple[str, list[str]]:
    """Rewrite text offline using a local seq2seq paraphrasing model."""
    if not is_ml_installed():
        raise HTTPException(
            status_code=503,
            detail="Offline AI mode is not enabled on this server. Please use Fast Polish.",
        )

    sentences = split_sentences(text)
    if len(sentences) > _MAX_LOCAL_SENTENCES:
        raise HTTPException(
            status_code=400,
            detail=f"Offline AI supports up to {_MAX_LOCAL_SENTENCES} sentences per request.",
        )

    import torch

    settings = get_settings()
    try:
        tokenizer, model = load_hf_paraphraser(settings.hf_humanizer_model)
    except Exception as exc:
        raise HTTPException(status_code=500, detail="Failed to initialize Offline AI model.") from exc

    num_beams = 4 if strength != "light" else 2
    do_sample = strength == "strong"

    def _paraphrase_sentence(sent: str) -> str:
        prompt = f"paraphrase: {sent} </s>"
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=256)
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=256,
                num_beams=num_beams,
                do_sample=do_sample,
                top_k=50 if do_sample else None,
                top_p=0.92 if do_sample else None,
                early_stopping=True,
            )
        decoded = tokenizer.decode(outputs[0], skip_special_tokens=True).strip()
        return decoded or sent

    combined = _map_paragraphs(
        text, lambda para: " ".join(_paraphrase_sentence(s) for s in split_sentences(para))
    )
    polished, _ = humanize_fast(combined, tone=tone, strength="light")
    notes = [f"Rewritten via Private Offline AI with '{tone}' tone."]
    return polished, notes
