"""Plagiarism & similarity checker.

Essay sentences are compared against (a) user-supplied reference texts and (b) pages found on
the web. Web pages are found by exact-phrase searches for the essay's own sentences (with a
keyword search as fallback when a phrase has no exact hits, which catches reworded copying);
the full text of every page found is then indexed, so each essay sentence is compared against
whole pages, not just the snippet a search returned. Searching runs in rounds: sentences that
are still unmatched after a round are searched next, until the query budget is spent.
Two signals are combined per sentence:

* containment – share of the sentence's word 3-grams found in the candidate passage
  (robust exact-copy signal, order-insensitive across the passage), and
* coverage    – share of the sentence's words that appear in the passage in the same
  order, in runs of 2+ words (catches near-exact copies with a few words swapped).

Nothing the user submits is persisted.
"""

import asyncio
import hashlib
import html
import re
import time
import unicodedata
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from threading import Lock
from typing import Literal
from urllib.parse import urlparse
import httpx
from app.config import get_settings
from app.schemas import (
    PlagiarismRequest,
    PlagiarismResponse,
    PlagiarismSentence,
    PlagiarismSource,
    SentenceMatch,
)
from app.services.checker import split_sentences

MatchType = Literal["none", "partial", "near", "exact"]

SHINGLE_SIZE = 3
MIN_MATCH_WORDS = 5  # shorter sentences ("Thank you.") are too generic to flag
MIN_WEB_QUERY_WORDS = 8
QUERY_PHRASE_WORDS = 14
EXACT_THRESHOLD = 0.9
NEAR_THRESHOLD = 0.7
PARTIAL_THRESHOLD = 0.45
MAX_CANDIDATES_PER_SENTENCE = 6
MAX_MATCHES_PER_SENTENCE = 3
MAX_MATCHED_TEXT_CHARS = 400

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
WEB_RESULTS_PER_QUERY = 5
WEB_CONCURRENCY = 6
WEB_TIMEOUT_SECONDS = 15.0
WEB_PAGE_MAX_CHARS = 300_000   # full page text indexed per result (raw_content), capped for memory
WEB_MAX_ROUNDS = 3             # search rounds: first a spread sample, then still-unmatched sentences
_WEB_CACHE_MAX = 256
_WEB_CACHE_TTL_SECONDS = 3600.0

_TOKEN_RE = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)?")
_TAG_RE = re.compile(r"<[^>]{0,200}>")
_QUOTE_MAP = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"', "–": "-", "—": "-"})


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------


def normalize_tokens(text: str) -> list[str]:
    normalized = unicodedata.normalize("NFKC", text).translate(_QUOTE_MAP).lower()
    return _TOKEN_RE.findall(normalized)


def shingles(tokens: list[str], size: int = SHINGLE_SIZE) -> set[tuple[str, ...]]:
    if len(tokens) < size:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def _ordered_coverage(sentence_tokens: list[str], passage_tokens: list[str]) -> float:
    """Fraction of sentence words found in order in the passage, counting runs of 2+ words."""
    if not sentence_tokens or not passage_tokens:
        return 0.0
    matcher = SequenceMatcher(None, sentence_tokens, passage_tokens, autojunk=False)
    covered = sum(block.size for block in matcher.get_matching_blocks() if block.size >= 2)
    return covered / len(sentence_tokens)


def classify(score: float) -> MatchType:
    if score >= EXACT_THRESHOLD:
        return "exact"
    if score >= NEAR_THRESHOLD:
        return "near"
    if score >= PARTIAL_THRESHOLD:
        return "partial"
    return "none"


def _truncate(text: str, limit: int = MAX_MATCHED_TEXT_CHARS) -> str:
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def _segment(text: str) -> list[tuple[int, str]]:
    """Return (paragraph_index, sentence) pairs, preserving paragraph membership."""
    out: list[tuple[int, str]] = []
    paragraph = 0
    for block in re.split(r"\n\s*\n", text.strip()):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        if not lines:
            continue
        for sentence in split_sentences(" ".join(ln.strip() for ln in lines)):
            out.append((paragraph, sentence))
        paragraph += 1
    return out


# ---------------------------------------------------------------------------
# Source index
# ---------------------------------------------------------------------------


@dataclass
class _Source:
    id: str
    type: Literal["reference", "web"]
    name: str
    url: str | None = None


@dataclass
class _Passage:
    source_id: str
    text: str
    tokens: list[str]
    shingle_count: int


@dataclass
class SourceIndex:
    """Inverted 3-gram index over passages (reference sentences/sentence pairs, web snippets)."""

    sources: dict[str, _Source] = field(default_factory=dict)
    passages: list[_Passage] = field(default_factory=list)
    inverted: dict[tuple[str, ...], set[int]] = field(default_factory=lambda: defaultdict(set))

    def _add_passage(self, source_id: str, text: str) -> None:
        tokens = normalize_tokens(text)
        if len(tokens) < 2:
            return
        grams = shingles(tokens)
        pid = len(self.passages)
        self.passages.append(_Passage(source_id, text, tokens, len(grams)))
        for gram in grams:
            self.inverted[gram].add(pid)

    def add_reference(self, source: _Source, text: str) -> None:
        self.sources[source.id] = source
        sentences = [s for _, s in _segment(text)]
        for i, sentence in enumerate(sentences):
            self._add_passage(source.id, sentence)
            # Sentence pairs catch essay sentences that straddle a reference boundary.
            if i + 1 < len(sentences):
                self._add_passage(source.id, f"{sentence} {sentences[i + 1]}")

    def add_web_snippet(self, source: _Source, snippet: str) -> None:
        self.sources.setdefault(source.id, source)
        self._add_passage(source.id, snippet)

    def add_web_page(self, source: _Source, page_text: str) -> None:
        """Index a page's full text like a reference: every sentence and sentence pair."""
        self.sources.setdefault(source.id, source)
        sentences = [sent for _, sent in _segment(page_text[:WEB_PAGE_MAX_CHARS])]
        for i, sentence in enumerate(sentences):
            self._add_passage(source.id, sentence)
            if i + 1 < len(sentences):
                self._add_passage(source.id, f"{sentence} {sentences[i + 1]}")

    def match(self, tokens: list[str]) -> list[tuple[str, float, str]]:
        """Return up to MAX_MATCHES_PER_SENTENCE (source_id, score, passage_text), best first,
        at most one per source."""
        grams = shingles(tokens)
        if not grams:
            return []
        hits: Counter[int] = Counter()
        for gram in grams:
            for pid in self.inverted.get(gram, ()):
                hits[pid] += 1
        if not hits:
            return []

        best_per_source: dict[str, tuple[float, str]] = {}
        for pid, count in hits.most_common(MAX_CANDIDATES_PER_SENTENCE * 3):
            passage = self.passages[pid]
            containment = count / len(grams)
            if containment < 0.15:
                continue
            score = max(containment, _ordered_coverage(tokens, passage.tokens))
            current = best_per_source.get(passage.source_id)
            # Prefer the higher score; on ties prefer the shorter (single-sentence) passage.
            if current is None or score > current[0] + 1e-9 or (
                abs(score - current[0]) <= 1e-9 and len(passage.text) < len(current[1])
            ):
                best_per_source[passage.source_id] = (score, passage.text)

        ranked = sorted(
            ((sid, min(1.0, sc), txt) for sid, (sc, txt) in best_per_source.items()),
            key=lambda item: item[1],
            reverse=True,
        )
        return ranked[:MAX_MATCHES_PER_SENTENCE]


# ---------------------------------------------------------------------------
# Web search (Tavily Search API)
# ---------------------------------------------------------------------------

_web_cache: "OrderedDict[str, tuple[float, list[dict]]]" = OrderedDict()
_web_cache_lock = Lock()


def _cache_get(key: str) -> list[dict] | None:
    with _web_cache_lock:
        entry = _web_cache.get(key)
        if entry is None:
            return None
        stored_at, results = entry
        if time.monotonic() - stored_at > _WEB_CACHE_TTL_SECONDS:
            del _web_cache[key]
            return None
        _web_cache.move_to_end(key)
        return results


def _cache_put(key: str, results: list[dict]) -> None:
    with _web_cache_lock:
        _web_cache[key] = (time.monotonic(), results)
        _web_cache.move_to_end(key)
        while len(_web_cache) > _WEB_CACHE_MAX:
            _web_cache.popitem(last=False)


def _clean_snippet(raw: object) -> str:
    if not isinstance(raw, str):
        return ""
    return " ".join(html.unescape(_TAG_RE.sub("", raw)).split())


def safe_http_url(raw: object) -> str | None:
    """Only pass through absolute http(s) URLs so the UI never renders javascript:/data: links."""
    if not isinstance(raw, str) or len(raw) > 2048:
        return None
    try:
        parsed = urlparse(raw.strip())
    except ValueError:
        return None
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return None
    return parsed.geturl()


def build_query_phrase(sentence: str) -> str:
    """Quote a distinctive run of words from the sentence for an exact-phrase search."""
    words = [w.strip("\"'“”‘’()[]") for w in sentence.split()]
    words = [w for w in words if w]
    if len(words) > QUERY_PHRASE_WORDS:
        start = (len(words) - QUERY_PHRASE_WORDS) // 2
        words = words[start : start + QUERY_PHRASE_WORDS]
    phrase = " ".join(words).rstrip(".,;:!?")
    return f'"{phrase}"'


def select_query_sentences(sentences: list[str], limit: int) -> list[int]:
    """Pick up to `limit` long-enough sentences spread evenly across the essay."""
    eligible = [i for i, s in enumerate(sentences) if len(normalize_tokens(s)) >= MIN_WEB_QUERY_WORDS]
    if len(eligible) <= limit:
        return eligible
    step = len(eligible) / limit
    return [eligible[int(i * step)] for i in range(limit)]


class WebSearchError(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


async def _tavily_search(client: httpx.AsyncClient, api_key: str, query: str, exact: bool = True) -> list[dict]:
    cache_key = hashlib.sha256(f"{int(exact)}:{query}".encode("utf-8")).hexdigest()
    cached = _cache_get(cache_key)
    if cached is not None:
        return cached

    try:
        response = await client.post(
            TAVILY_SEARCH_URL,
            json={
                "query": query,
                "search_depth": "basic",
                "max_results": WEB_RESULTS_PER_QUERY,
                "chunks_per_source": 3,
                # exact=True: only pages containing the quoted phrase (verbatim copying).
                # exact=False: keyword search, used when the phrase has no exact hits (reworded copying).
                "exact_match": exact,
                "include_answer": False,
                # Full page text, so every essay sentence can be compared against the whole page.
                "include_raw_content": "text",
            },
            headers={"Accept": "application/json", "Authorization": f"Bearer {api_key}"},
        )
    except httpx.TimeoutException as exc:
        raise WebSearchError("Some web searches timed out; results may be incomplete.") from exc
    except httpx.RequestError as exc:
        raise WebSearchError("Could not reach the web search provider.") from exc

    if response.status_code in (401, 403):
        raise WebSearchError("Web search authentication failed on the server.")
    if response.status_code in (429, 432, 433, 434):
        raise WebSearchError("Web search quota or rate limit reached; results may be incomplete.")
    if response.status_code >= 400:
        raise WebSearchError(f"Web search provider returned an error (HTTP {response.status_code}).")

    try:
        raw_results = response.json().get("results", [])
    except (ValueError, AttributeError) as exc:
        raise WebSearchError("Web search returned an unexpected response.") from exc

    results: list[dict] = []
    for item in raw_results if isinstance(raw_results, list) else []:
        if not isinstance(item, dict):
            continue
        url = safe_http_url(item.get("url"))
        if not url:
            continue
        # Tavily joins the page's matching chunks with " [...] "; index each chunk separately.
        content = item.get("content") if isinstance(item.get("content"), str) else ""
        snippets = [_clean_snippet(chunk) for chunk in content.split("[...]")[:6]]
        raw = item.get("raw_content")
        page_text = _clean_snippet(raw[:WEB_PAGE_MAX_CHARS]) if isinstance(raw, str) else ""
        results.append(
            {
                "url": url,
                "title": _clean_snippet(item.get("title")) or urlparse(url).netloc,
                "snippets": [s for s in snippets if s],
                "page_text": page_text,
            }
        )
    _cache_put(cache_key, results)
    return results


def _strip_quotes(query: str) -> str:
    return query.strip('"')


async def _collect_web_sources(
    index: SourceIndex, sentences: list[str], api_key: str, max_queries: int
) -> tuple[int, list[str]]:
    """Find web sources in rounds and index the full text of every page found.

    Round 1 searches an evenly spread sample of sentences. Each later round searches only the
    sentences that are still unmatched, so a copied passage whose source was found through one
    sentence costs no further queries, and the budget goes to the parts not yet explained. A
    phrase search with no exact hits is retried as a keyword search, which finds the source of
    lightly reworded copying; the matcher then measures how close the wording is."""
    tokens_by_sentence = [normalize_tokens(sent) for sent in sentences]
    eligible = [i for i, toks in enumerate(tokens_by_sentence) if len(toks) >= MIN_WEB_QUERY_WORDS]
    if not eligible:
        return 0, ["No sentences were long enough to search the web (8+ words needed)."]

    semaphore = asyncio.Semaphore(WEB_CONCURRENCY)
    warnings: list[str] = []
    url_to_id: dict[str, str] = {}
    searched: set[str] = set()
    queries_used = 0

    def is_matched(i: int) -> bool:
        matches = index.match(tokens_by_sentence[i])
        return bool(matches) and matches[0][1] >= PARTIAL_THRESHOLD

    def index_results(all_results: list[list[dict]]) -> None:
        for results in all_results:
            for result in results:
                source_id = url_to_id.setdefault(result["url"], f"web-{len(url_to_id) + 1}")
                source = _Source(id=source_id, type="web", name=result["title"], url=result["url"])
                if result.get("page_text"):
                    index.add_web_page(source, result["page_text"])
                for snippet in result["snippets"]:
                    index.add_web_snippet(source, snippet)

    async with httpx.AsyncClient(timeout=WEB_TIMEOUT_SECONDS, follow_redirects=False) as client:

        async def run(query: str) -> tuple[list[dict], int]:
            """Exact-phrase search, then a keyword search if nothing contained the phrase.
            Returns the results and how many queries were spent."""
            async with semaphore:
                try:
                    results = await _tavily_search(client, api_key, query, exact=True)
                    if results:
                        return results, 1
                    return await _tavily_search(client, api_key, _strip_quotes(query), exact=False), 2
                except WebSearchError as exc:
                    warnings.append(exc.message)
                    return [], 1

        for round_no in range(WEB_MAX_ROUNDS):
            remaining = max_queries - queries_used
            if remaining <= 0:
                break
            candidates = [i for i in eligible if build_query_phrase(sentences[i]) not in searched]
            if round_no > 0:
                candidates = [i for i in candidates if not is_matched(i)]
            if not candidates:
                break
            # Each search may spend two queries (phrase, then keyword fallback).
            picks = select_query_sentences([sentences[i] for i in candidates], max(1, remaining // 2))
            queries = list(dict.fromkeys(build_query_phrase(sentences[candidates[p]]) for p in picks))
            searched.update(queries)

            outcomes = await asyncio.gather(*(run(q) for q in queries))
            queries_used += sum(spent for _, spent in outcomes)
            index_results([results for results, _ in outcomes])

    return queries_used, list(dict.fromkeys(warnings))


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------


def is_web_search_enabled() -> bool:
    return bool(get_settings().tavily_api_key.get_secret_value().strip())


def _verdict(percent: float) -> Literal["Original", "Some Overlap", "High Similarity"]:
    if percent >= 40.0:
        return "High Similarity"
    if percent >= 15.0:
        return "Some Overlap"
    return "Original"


def score_essay(text: str, index: SourceIndex) -> tuple[list[PlagiarismSentence], list[PlagiarismSource], float, int, int]:
    segmented = _segment(text)
    sentence_results: list[PlagiarismSentence] = []
    total_words = 0
    matched_words = 0.0
    per_source_sentences: Counter[str] = Counter()
    per_source_words: Counter[str] = Counter()

    for idx, (paragraph, sentence) in enumerate(segmented):
        tokens = normalize_tokens(sentence)
        word_count = len(tokens)
        total_words += word_count

        matches = index.match(tokens) if word_count >= MIN_MATCH_WORDS else []
        matches = [m for m in matches if m[1] >= PARTIAL_THRESHOLD]
        best_score = matches[0][1] if matches else 0.0
        match_type = classify(best_score)

        if match_type != "none":
            weight = 1.0 if match_type in ("exact", "near") else best_score
            matched_words += word_count * weight
            top_source = matches[0][0]
            per_source_sentences[top_source] += 1
            per_source_words[top_source] += word_count

        sentence_results.append(
            PlagiarismSentence(
                index=idx,
                paragraph=paragraph,
                text=sentence,
                match_type=match_type,
                similarity=round(best_score * 100.0, 1),
                matches=[
                    SentenceMatch(source_id=sid, similarity=round(score * 100.0, 1), matched_text=_truncate(passage))
                    for sid, score, passage in matches
                ],
            )
        )

    # Report every source that matched at least one sentence (even if never the top match).
    involved = {m.source_id for s in sentence_results for m in s.matches}
    sources = [
        PlagiarismSource(
            id=src.id,
            type=src.type,
            name=src.name,
            url=src.url,
            matched_sentences=per_source_sentences.get(src.id, 0),
            percent=round(100.0 * per_source_words.get(src.id, 0) / total_words, 1) if total_words else 0.0,
        )
        for src in index.sources.values()
        if src.id in involved
    ]
    sources.sort(key=lambda s: (s.percent, s.matched_sentences), reverse=True)

    percent = round(min(100.0, 100.0 * matched_words / total_words), 1) if total_words else 0.0
    return sentence_results, sources, percent, total_words, int(round(matched_words))


async def check_plagiarism(payload: PlagiarismRequest) -> PlagiarismResponse:
    settings = get_settings()
    index = SourceIndex()
    warnings: list[str] = []

    for i, ref in enumerate(payload.references, start=1):
        index.add_reference(_Source(id=f"ref-{i}", type="reference", name=ref.name), ref.text)

    web_used = False
    web_queries = 0
    if payload.search_web:
        api_key = settings.tavily_api_key.get_secret_value().strip()
        if not api_key:
            warnings.append("Web search is not enabled on this server; only reference texts were compared.")
        else:
            sentences = [s for _, s in _segment(payload.text)]
            web_queries, web_warnings = await _collect_web_sources(
                index, sentences, api_key, settings.plagiarism_max_web_queries
            )
            warnings.extend(web_warnings)
            web_used = web_queries > 0

    sentence_results, sources, percent, total_words, matched_words = score_essay(payload.text, index)

    if web_used:
        warnings.append(
            f"Web check ran {web_queries} searches and compared every sentence against the full text of "
            "each page found; it cannot see paywalled or unindexed sources."
        )

    return PlagiarismResponse(
        similarity_percent=percent,
        verdict=_verdict(percent),
        word_count=total_words,
        matched_word_count=matched_words,
        sentence_count=len(sentence_results),
        sources=sources,
        sentences=sentence_results,
        web_search_used=web_used,
        web_queries=web_queries,
        warnings=warnings,
    )
