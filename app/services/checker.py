import hashlib
import math
import re
from collections import OrderedDict
from statistics import pstdev
from threading import Lock
from app.config import get_settings
from app.schemas import CheckResponse, MetricsBreakdown, SentenceAnalysis
from app.services.ml_runtime import is_ml_installed, load_hf_detector

# Phrases strongly over-represented in chatbot output. Each hit is solid evidence on its own.
AI_CLICHES: tuple[str, ...] = (
    # classic LLM vocabulary
    "delve", "delve into", "tapestry", "testament", "multifaceted", "underscore", "underscores",
    "paramount", "in conclusion", "furthermore", "moreover", "in today's fast-paced world",
    "it is important to note", "it's important to note", "it is worth noting", "it's worth noting",
    "plays a crucial role", "plays a vital role", "plays a pivotal role", "pivotal role", "game-changer",
    "navigate the complexities", "ever-evolving landscape", "ever-changing landscape", "nuanced",
    "unlock the potential", "in the realm of", "a myriad of", "a plethora of", "embark on",
    "in an era of", "at the forefront of", "a rich tapestry", "stands as a", "serves as a testament",
    "a beacon of", "harness the power", "cutting-edge", "deep dive", "dive into", "key takeaways",
    "for generations to come", "a better future", "a fundamental shift", "a unique set of challenges",
    "one of the most significant", "has never been easier", "take it to the next level",
    "to the next level", "the key is", "in summary", "to sum up", "a testament to",
    # email / letter boilerplate
    "i hope this email finds you well", "i hope this message finds you well", "i wanted to reach out",
    "at your earliest convenience", "thank you for your time and consideration",
    "please don't hesitate to", "please do not hesitate to", "i look forward to hearing from you",
    # marketing boilerplate
    "whether you're a", "whether you are a", "experience the difference", "designed to help you",
    "achieve your goals", "stay organized", "intuitive interface", "powerful features",
    "adapts to your unique needs",
    # resume / cover-letter boilerplate
    "results-driven", "proven track record", "cross-functional", "detail-oriented", "adept at",
    "passionate about", "strong communication skills", "spearheaded", "fostering a culture",
    "drive business growth", "highly motivated", "self-starter", "team player",
    "excellent problem-solving", "dynamic professional", "demonstrated ability", "continuous learning",
    "i am writing to express", "express my strong interest", "strong interest in", "i am confident in my ability",
    "confident in my ability to", "excited about the opportunity", "bring my skills", "contribute to your team",
    "a passion for", "shares my passion", "thrilled to", "excited to share", "new chapter", "incredible journey",
    "grateful for the", "along the way", "looking forward to the", "challenges and opportunities",
    # explainer / summary boilerplate
    "it may be helpful to", "consult a healthcare professional", "thought-provoking", "explores themes of",
    "vivid descriptions", "complex characters", "marked a shift", "major economic and social",
    "offers greater flexibility", "it is essential to", "it's essential to", "when choosing a",
    "factors such as", "a wide range of", "a variety of", "both physical and mental",
)

# Words that chatbots overuse but people also use. Weak evidence; only adds up in bulk.
AI_WEAK_MARKERS: tuple[str, ...] = (
    "additionally", "consequently", "comprehensive", "utilize", "leverage", "leveraging", "foster",
    "fostering", "elevate", "seamless", "seamlessly", "robust", "streamline", "enhance", "enhancing",
    "ensure", "ensuring", "crucial", "vital", "essential", "significant", "significantly", "innovative",
    "transformative", "transform", "transformed", "empower", "dynamic", "optimize", "optimized",
    "landscape", "realm", "journey", "holistic", "synergy", "intricate", "meticulous", "invaluable",
    "profound", "well-being", "best practices", "high-quality", "stakeholders", "key milestones",
    "valuable", "various", "intentional", "unique", "impactful", "actionable", "scalable",
    # generic filler that chatbots use to sound balanced and helpful
    "the right approach", "with the right", "new challenges", "is important", "are important",
    "more productive", "work faster", "work together", "it appears that", "would appreciate",
    "the opportunity to", "works best for you", "please let me know", "clear rules", "daily life",
    "daily routines", "in real time", "make a difference",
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
    "however",
    "therefore",
    "by ",
    "with ",
    "this ",
    "these ",
)

# "a, b, and c" lists: chatbots reach for groups of three far more often than people do.
_TRICOLON_RE = re.compile(r"\b[\w'-]+(?: [\w'-]+){0,3}, [\w'-]+(?: [\w'-]+){0,3},? (?:and|or) [\w'-]+", re.IGNORECASE)
# Trailing participle clause: ", ensuring smooth delivery" / ", resulting in faster pages".
_TRAILING_ING_RE = re.compile(r",\s+(?:ensuring|resulting in|allowing|enabling|making|fostering|highlighting|providing|leading to|creating|helping)\b", re.IGNORECASE)
# "isn't just X — it's Y" / "not just X, but Y"
_NOT_JUST_RE = re.compile(r"\b(?:isn't|is not|aren't|are not|not) (?:just|only|merely)\b.{1,120}?(?:\bit's\b|\bbut\b|—|;)", re.IGNORECASE)
_CONTRACTION_RE = re.compile(r"\b\w+'(?:t|s|re|ve|ll|d|m)\b", re.IGNORECASE)
_FIRST_PERSON_RE = re.compile(r"\b(?:i|i'm|i've|i'd|i'll|me|my|mine)\b", re.IGNORECASE)
_DIGIT_RE = re.compile(r"\d")
_INFORMAL_RE = re.compile(
    r"\b(?:so|anyway|kinda|sorta|gonna|wanna|lol|yeah|nope|okay|ok|pretty much|sure|cheers|quick one|"
    r"turns out|honestly|basically|stuff|thing is)\b",
    re.IGNORECASE,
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


def _find_phrases(text: str, phrases: tuple[str, ...]) -> list[str]:
    lowered = text.lower().replace("’", "'")
    matches = [p for p in phrases if re.search(rf"(?<![\w-]){re.escape(p)}(?![\w-])", lowered)]
    # Drop a phrase when a longer matched phrase already contains it ("delve" inside "delve into").
    return [m for m in dict.fromkeys(matches) if not any(m != o and m in o for o in matches)]


def _find_cliches(text: str) -> list[str]:
    return _find_phrases(text, AI_CLICHES)


def _human_signals(sentence: str) -> list[str]:
    """Traits that are much more common in human writing than in chatbot output."""
    signals: list[str] = []
    if _FIRST_PERSON_RE.search(sentence):
        signals.append("first person")
    if sentence.rstrip().endswith(("?", "!")):
        signals.append("question/exclamation")
    if len(_DIGIT_RE.findall(sentence)) >= 1:
        signals.append("specific numbers")
    if _INFORMAL_RE.search(sentence):
        signals.append("informal wording")
    if "(" in sentence or '"' in sentence or "`" in sentence:
        signals.append("quotes or asides")
    return signals


def _score_sentence(
    sentence: str,
    word_count: int,
    avg_len: float,
    sentence_count: int,
    repeated_starter: bool,
) -> SentenceAnalysis:
    score = 30.0
    reasons: list[str] = []

    cliches = _find_cliches(sentence)
    if cliches:
        score += min(48.0, 20.0 * len(cliches))
        reasons.append(f"AI phrasing: {', '.join(repr(c) for c in cliches[:3])}")

    weak = [w for w in _find_phrases(sentence, AI_WEAK_MARKERS) if w not in cliches]
    if weak:
        score += min(24.0, 8.0 * len(weak))
        reasons.append(f"Overused AI vocabulary: {', '.join(repr(w) for w in weak[:3])}")

    lowered = sentence.lower().lstrip("\"'(")
    if any(lowered.startswith(st if st.endswith(" ") else st + ",") or lowered.startswith(st + " ") for st in ROBOTIC_STARTERS[:10]):
        score += 12.0
        reasons.append("Formal AI transition starter")

    if _NOT_ONLY_RE.search(sentence) or _NOT_JUST_RE.search(sentence):
        score += 16.0
        reasons.append("'Not just X, but Y' contrast pattern")

    if _TRICOLON_RE.search(sentence):
        score += 10.0
        reasons.append("List of three, a favourite AI rhythm")

    if _TRAILING_ING_RE.search(sentence):
        score += 12.0
        reasons.append("Trailing '-ing' clause (', ensuring…', ', resulting in…')")

    if "—" in sentence:
        score += 8.0
        reasons.append("Em dash, heavily used by chatbots")

    if repeated_starter:
        score += 10.0
        reasons.append("Repetitive sentence opening")

    if sentence_count >= 3 and avg_len > 0:
        rel_diff = abs(word_count - avg_len) / avg_len
        if rel_diff <= 0.25 and 8 <= word_count <= 40:
            score += 12.0
            reasons.append("Uniform sentence length matching AI rhythm")
        elif word_count <= 5 or rel_diff >= 0.6:
            score -= 12.0

    human = _human_signals(sentence)
    if human:
        # "I hope this email finds you well" is first person but still boilerplate.
        score -= min(34.0, 12.0 * len(human)) * (0.35 if cliches else 1.0)
    if _CONTRACTION_RE.search(lowered) and not cliches:
        score -= 6.0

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

    # Document-level evidence: AI text is evenly paced, marker-dense and lacks a personal voice.
    uniformity = max(0.0, (50.0 - burstiness) * 0.5) if sentence_count >= 4 else 0.0
    weak_hits = len(_find_phrases(cleaned, AI_WEAK_MARKERS))
    per_100_words = 100.0 / max(30.0, word_count)
    marker_density = min(24.0, (cliche_count * 7.0 + weak_hits * 2.5) * per_100_words * 1.6)
    repetition_bonus = min(10.0, repeated_count * 4.0)
    human_sentences = sum(1 for s in sentences if _human_signals(s) and not _find_cliches(s))
    human_ratio = human_sentences / len(sentences) if sentences else 0.0
    voice_penalty = 28.0 * human_ratio if sentence_count >= 2 else 12.0 * human_ratio

    heuristic_score = round(
        max(
            3.0,
            min(98.0, avg_sentence_ai * 0.8 + uniformity + marker_density + repetition_bonus - voice_penalty),
        ),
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
