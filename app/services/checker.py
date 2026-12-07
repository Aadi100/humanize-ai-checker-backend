import hashlib
import math
import re
from collections import OrderedDict
from statistics import pstdev
from threading import Lock
from app.config import get_settings
from app.schemas import CheckResponse, MetricsBreakdown, SentenceAnalysis
from app.services.ml_runtime import is_ml_installed, load_hf_detector

# High-signal AI cliché words and phrases commonly overrepresented in LLM outputs
AI_CLICHES: tuple[str, ...] = (
    "delve",
    "delve into",
    "tapestry",
    "testament",
    "multifaceted",
    "underscore",
    "underscores",
    "paramount",
    "in conclusion",
    "furthermore",
    "moreover",
    "additionally",
    "consequently",
    "in today's fast-paced world",
    "it is important to note",
    "it's important to note",
    "plays a crucial role",
    "pivotal role",
    "game-changer",
    "seamlessly",
    "comprehensive",
    "utilize",
    "leverage",
    "foster",
    "navigate the complexities",
    "ever-evolving landscape",
    "nuanced",
    "elevate",
    "unlock the potential",
)

ROBOTIC_STARTERS: tuple[str, ...] = (
    "furthermore",
    "moreover",
    "additionally",
    "consequently",
    "in conclusion",
    "overall",
    "importantly",
    "ultimately",
    "notably",
)

_ABBREVIATIONS = r"(?<!Dr)(?<!Mr)(?<!Mrs)(?<!Ms)(?<!Prof)(?<!e\.g)(?<!i\.e)(?<!vs)(?<!etc)"
_SENTENCE_SPLIT_RE = re.compile(rf"{_ABBREVIATIONS}(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")
# Bounded quantifier prevents catastrophic backtracking (ReDoS)
_NOT_ONLY_RE = re.compile(r"\bnot only\b.{1,200}?\bbut also\b", re.IGNORECASE)


def split_sentences(text: str) -> list[str]:
    """Split text into trimmed sentences while keeping paragraph boundaries intact."""
    cleaned = text.strip()
    if not cleaned:
        return []
    parts: list[str] = []
    for block in re.split(r"\n+", cleaned):
        block = block.strip()
        if not block:
            continue
        sentences = _SENTENCE_SPLIT_RE.split(block)
        parts.extend(s.strip() for s in sentences if s.strip())
    return parts


def _extract_words(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def _find_cliches(text: str) -> list[str]:
    lowered = text.lower()
    matches: list[str] = []
    for phrase in AI_CLICHES:
        pattern = rf"\b{re.escape(phrase)}\b"
        if re.search(pattern, lowered):
            matches.append(phrase)
    return list(dict.fromkeys(matches))


def _score_sentence(
    sentence: str,
    word_count: int,
    avg_len: float,
    sentence_count: int,
    repeated_starter: bool,
) -> SentenceAnalysis:
    score = 22.0
    reasons: list[str] = []

    cliches = _find_cliches(sentence)
    if cliches:
        cliche_boost = min(45.0, 18.0 * len(cliches))
        score += cliche_boost
        reasons.append(f"AI phrasing: {', '.join(repr(c) for c in cliches[:3])}")

    lowered = sentence.lower().lstrip("\"'(")
    if any(lowered.startswith(starter + ",") or lowered.startswith(starter + " ") for starter in ROBOTIC_STARTERS):
        score += 14.0
        reasons.append("Formal AI transition starter")

    if _NOT_ONLY_RE.search(sentence):
        score += 16.0
        reasons.append("Symmetric 'not only ... but also' pattern")

    if repeated_starter:
        score += 12.0
        reasons.append("Repetitive sentence opening")

    if sentence_count >= 3 and avg_len > 0:
        rel_diff = abs(word_count - avg_len) / avg_len
        if rel_diff <= 0.18 and 12 <= word_count <= 28:
            score += 15.0
            reasons.append("Uniform sentence length matching AI rhythm")
        elif word_count <= 7 or rel_diff >= 0.45:
            score -= 10.0

    if re.search(r"\b(don't|can't|won't|it's|that's|i'm|we're|you're|they're|isn't|aren't|doesn't)\b", lowered):
        score -= 8.0

    clamped = round(max(2.0, min(98.0, score)), 1)
    if not reasons and clamped >= 45.0:
        reasons.append("Predictable structure and phrasing")

    label = "high" if clamped >= 65.0 else ("medium" if clamped >= 38.0 else "low")
    return SentenceAnalysis(text=sentence, ai_score=clamped, label=label, reasons=reasons)


_ML_CACHE_MAX = 128
_ml_cache: "OrderedDict[str, float]" = OrderedDict()
_ml_cache_lock = Lock()


def _cached_ml_probability(text: str, model_name: str) -> float:
    """Memoize detector output by text hash (no text is retained) so a Check followed by a
    Humanize on the same draft doesn't run the neural model twice."""
    key = hashlib.sha256(f"{model_name}|{text}".encode("utf-8")).hexdigest()
    with _ml_cache_lock:
        if key in _ml_cache:
            _ml_cache.move_to_end(key)
            return _ml_cache[key]
    prob = _run_ml_detector(text, model_name)
    with _ml_cache_lock:
        _ml_cache[key] = prob
        _ml_cache.move_to_end(key)
        while len(_ml_cache) > _ML_CACHE_MAX:
            _ml_cache.popitem(last=False)
    return prob


def _run_ml_detector(text: str, model_name: str) -> float:
    """Return AI probability on a 0-100 scale using a local sequence classifier."""
    import torch

    tokenizer, model = load_hf_detector(model_name)
    encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=-1).squeeze().tolist()

    if not isinstance(probs, list) or len(probs) < 2:
        return 50.0

    id2label = getattr(model.config, "id2label", {}) or {}
    ai_index = 1
    for idx, label in id2label.items():
        lower_label = str(label).lower()
        if any(tag in lower_label for tag in ("fake", "ai", "generated", "chatgpt", "machine")):
            ai_index = int(idx)
            break
    return round(float(probs[ai_index]) * 100.0, 1)


def analyze_text(text: str, use_ml_detector: bool = False) -> CheckResponse:
    """Analyze text with stylometric heuristics and optional local ML detector."""
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")

    sentences = split_sentences(cleaned)
    words = _extract_words(cleaned)
    word_count = len(words)
    sentence_count = max(1, len(sentences))

    sent_lengths = [max(1, len(_extract_words(s))) for s in sentences] or [word_count]
    avg_len = sum(sent_lengths) / len(sent_lengths)
    std_len = pstdev(sent_lengths) if len(sent_lengths) > 1 else 0.0
    cv = (std_len / avg_len) if avg_len > 0 else 0.0

    burstiness = round(min(100.0, (cv / 0.65) * 100.0), 1) if len(sent_lengths) > 1 else 35.0

    unique_words = len(set(words))
    raw_ttr = (unique_words / word_count) * 100.0 if word_count > 0 else 0.0
    vocab_richness = round(min(100.0, raw_ttr if word_count < 40 else (unique_words / math.sqrt(word_count)) * 11.5), 1)

    matched_cliches = _find_cliches(cleaned)
    cliche_count = len(matched_cliches)

    starters = [(_extract_words(s)[:1] or [""])[0] for s in sentences]
    sentence_analyses: list[SentenceAnalysis] = []
    repeated_count = 0
    for idx, sent in enumerate(sentences):
        repeated = idx > 0 and starters[idx] != "" and starters[idx] == starters[idx - 1]
        if repeated:
            repeated_count += 1
        sentence_analyses.append(
            _score_sentence(
                sentence=sent,
                word_count=sent_lengths[idx],
                avg_len=avg_len,
                sentence_count=sentence_count,
                repeated_starter=repeated,
            )
        )

    avg_sentence_ai = sum(s.ai_score for s in sentence_analyses) / len(sentence_analyses)

    uniformity_penalty = max(0.0, (55.0 - burstiness) * 0.45) if sentence_count >= 3 else 0.0
    cliche_density_bonus = min(22.0, (cliche_count / max(1.0, word_count / 60.0)) * 7.5)
    repetition_bonus = min(10.0, repeated_count * 4.0)

    heuristic_score = round(
        max(3.0, min(98.0, avg_sentence_ai * 0.72 + uniformity_penalty + cliche_density_bonus + repetition_bonus)),
        1,
    )

    warnings: list[str] = []
    ml_prob: float | None = None
    overall_score = heuristic_score

    if use_ml_detector:
        if not is_ml_installed():
            warnings.append(
                "Deep Scan (ML) skipped because optional ML packages are not installed on this server. Showing stylometric score."
            )
        else:
            try:
                settings = get_settings()
                ml_prob = _cached_ml_probability(cleaned, settings.hf_detector_model)
                overall_score = round(heuristic_score * 0.45 + ml_prob * 0.55, 1)
            except Exception:
                warnings.append("Deep Scan (ML) is currently unavailable; showing stylometric score.")

    verdict = (
        "Likely AI" if overall_score >= 65.0 else ("Mixed / Edited" if overall_score >= 38.0 else "Likely Human")
    )

    return CheckResponse(
        overall_score=overall_score,
        verdict=verdict,
        metrics=MetricsBreakdown(
            burstiness=burstiness,
            avg_sentence_length=round(avg_len, 1),
            vocabulary_richness=vocab_richness,
            cliche_count=cliche_count,
            matched_cliches=matched_cliches,
            sentence_count=sentence_count,
            word_count=word_count,
            ml_ai_probability=ml_prob,
        ),
        sentences=sentence_analyses,
        warnings=warnings,
    )
