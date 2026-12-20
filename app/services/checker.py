"""AI-writing check: every score comes from the neural detector in app/services/detector.py.

The text is scored twice:
- as a whole (in chunks of up to ~600 tokens when long), for the overall probability, and
- in short passages of a few sentences each, for the sentence highlighting. Single sentences are
  too short for the model to judge reliably, so each sentence shows its passage's probability.
Burstiness, sentence length and vocabulary variety are reported as descriptive statistics only;
they don't affect the score.
"""

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from statistics import pstdev

from app.schemas import CheckResponse, MetricsBreakdown, SentenceAnalysis
from app.services.detector import detector

MAX_PASSAGES = 20          # caps model passes for long texts
MIN_PASSAGE_WORDS = 45     # below this the model has too little context
CHUNK_TOKEN_BUDGET = 600   # overall-score chunks stay inside the model's 768-token window
SHORT_TEXT_WORDS = 50

HIGH = 70.0
MEDIUM = 40.0

_ABBREVIATIONS = r"(?<!Dr)(?<!Mr)(?<!Mrs)(?<!Ms)(?<!Prof)(?<!e\.g)(?<!i\.e)(?<!vs)(?<!etc)"
_SENTENCE_SPLIT_RE = re.compile(rf"{_ABBREVIATIONS}(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")
_WORD_RE = re.compile(r"[A-Za-z0-9']+")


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


def _label(score: float) -> str:
    return "high" if score >= HIGH else ("medium" if score >= MEDIUM else "low")


def _group_passages(sentences: list[str], word_counts: list[int], total_words: int) -> list[list[int]]:
    """Group consecutive sentence indexes into passages of roughly equal size."""
    target = max(MIN_PASSAGE_WORDS, math.ceil(total_words / MAX_PASSAGES))
    passages: list[list[int]] = []
    current: list[int] = []
    words = 0
    for i, count in enumerate(word_counts):
        current.append(i)
        words += count
        if words >= target:
            passages.append(current)
            current, words = [], 0
    if current:
        # A short tail is merged into the previous passage instead of being judged alone.
        if passages and words < target / 2:
            passages[-1].extend(current)
        else:
            passages.append(current)
    return passages


def _token_chunks(sentences: list[str]) -> list[tuple[str, int]]:
    """Split the text (by sentence) into chunks that fit the model window, with token counts."""
    chunks: list[tuple[str, int]] = []
    current: list[str] = []
    tokens = 0
    for sent in sentences:
        n = detector.count_tokens(sent)
        if current and tokens + n > CHUNK_TOKEN_BUDGET:
            chunks.append((" ".join(current), tokens))
            current, tokens = [], 0
        current.append(sent)
        tokens += n
    if current:
        chunks.append((" ".join(current), tokens))
    return chunks


Progress = Callable[[int, int], None]  # (texts scored so far, texts the model has to score)


@dataclass
class _Prepared:
    cleaned: str
    sentences: list[str]
    words: list[str]
    sent_lengths: list[int]
    passages: list[list[int]]
    passage_texts: list[str]
    chunks: list[tuple[str, int]]

    @property
    def single_pass(self) -> bool:
        """A text that fits in one chunk and one passage is scored once, as written."""
        return len(self.chunks) == 1 and len(self.passages) == 1


def _prepare(text: str) -> _Prepared:
    cleaned = text.strip()
    if not cleaned:
        raise ValueError("Input text cannot be empty.")
    sentences = split_sentences(cleaned) or [cleaned]
    words = _extract_words(cleaned)
    sent_lengths = [max(1, len(_extract_words(s))) for s in sentences]
    passages = _group_passages(sentences, sent_lengths, len(words))
    passage_texts = [" ".join(sentences[i] for i in group) for group in passages]
    return _Prepared(cleaned, sentences, words, sent_lengths, passages, passage_texts, _token_chunks(sentences))


def overall_score(text: str, progress: Progress | None = None, background: bool = False) -> float:
    """Just the headline AI percentage (0-100), the same number analyze_text reports as
    overall_score, without scoring the passages used for sentence highlighting. Because the
    detector caches what it scores, a later analyze_text of the same text only adds the passages."""
    prep = _prepare(text)
    if prep.single_pass:
        return round(detector.probabilities([prep.cleaned], progress, background)[0] * 100.0, 1)
    probs = detector.probabilities([c for c, _ in prep.chunks], progress, background)
    total_tokens = sum(n for _, n in prep.chunks) or 1
    return round(sum(p * n for p, (_, n) in zip(probs, prep.chunks)) / total_tokens * 100.0, 1)


def analyze_text(text: str, progress: Progress | None = None, background: bool = False) -> CheckResponse:
    prep = _prepare(text)
    cleaned, sentences, words = prep.cleaned, prep.sentences, prep.words
    sent_lengths, passages, passage_texts, chunks = prep.sent_lengths, prep.passages, prep.passage_texts, prep.chunks
    word_count = len(words)

    # One batched model call for both views. A text that fits in one chunk and one passage is
    # scored once.
    if prep.single_pass:
        overall_prob = detector.probabilities([cleaned], progress, background)[0]
        passage_probs = [overall_prob]
    else:
        probs = detector.probabilities([c for c, _ in chunks] + passage_texts, progress, background)
        chunk_probs, passage_probs = probs[: len(chunks)], probs[len(chunks) :]
        total_tokens = sum(n for _, n in chunks) or 1
        overall_prob = sum(p * n for p, (_, n) in zip(chunk_probs, chunks)) / total_tokens

    sentence_scores = [0.0] * len(sentences)
    for group, prob in zip(passages, passage_probs):
        for i in group:
            sentence_scores[i] = round(prob * 100.0, 1)

    sentence_analyses = [
        SentenceAnalysis(text=sent, ai_score=score, label=_label(score), reasons=[])
        for sent, score in zip(sentences, sentence_scores)
    ]

    overall_score = round(overall_prob * 100.0, 1)
    verdict = "Likely AI" if overall_score >= HIGH else ("Mixed / Edited" if overall_score >= MEDIUM else "Likely Human")

    avg_len = sum(sent_lengths) / len(sent_lengths)
    cv = (pstdev(sent_lengths) / avg_len) if len(sent_lengths) > 1 and avg_len else 0.0
    burstiness = round(min(100.0, (cv / 0.65) * 100.0), 1) if len(sent_lengths) > 1 else 0.0
    unique_words = len(set(words))
    vocab = (unique_words / word_count) * 100.0 if word_count < 40 else (unique_words / math.sqrt(word_count)) * 11.5
    vocab_richness = round(min(100.0, vocab), 1) if word_count else 0.0

    warnings: list[str] = []
    if word_count < SHORT_TEXT_WORDS:
        warnings.append(
            f"Short texts are hard to judge. For a reliable result, check at least {SHORT_TEXT_WORDS * 2} words."
        )

    return CheckResponse(
        overall_score=overall_score,
        verdict=verdict,
        metrics=MetricsBreakdown(
            burstiness=burstiness,
            avg_sentence_length=round(avg_len, 1),
            vocabulary_richness=vocab_richness,
            sentence_count=len(sentences),
            word_count=word_count,
            passages_scored=len(passages),
        ),
        sentences=sentence_analyses,
        warnings=warnings,
    )
