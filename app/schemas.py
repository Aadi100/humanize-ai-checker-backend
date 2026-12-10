import re
from typing import Literal
from pydantic import BaseModel, Field, field_validator
from app.security import sanitize_text_input

MAX_TEXT_LENGTH = 15000


class CheckRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, description="Text to analyze.")

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return sanitize_text_input(value)


class SentenceAnalysis(BaseModel):
    text: str
    ai_score: float = Field(..., ge=0.0, le=100.0, description="AI probability of the passage this sentence belongs to.")
    label: Literal["low", "medium", "high"]
    reasons: list[str] = Field(default_factory=list)


class MetricsBreakdown(BaseModel):
    """Descriptive statistics. They are shown for context and don't affect the AI score."""

    burstiness: float = Field(..., description="Sentence-length variation (0-100).")
    avg_sentence_length: float
    vocabulary_richness: float = Field(..., description="Length-adjusted unique-word ratio (0-100).")
    sentence_count: int
    word_count: int
    passages_scored: int = Field(..., description="Number of passages the model scored for highlighting.")


class CheckResponse(BaseModel):
    overall_score: float = Field(..., ge=0.0, le=100.0)
    verdict: Literal["Likely Human", "Mixed / Edited", "Likely AI"]
    metrics: MetricsBreakdown
    sentences: list[SentenceAnalysis]
    warnings: list[str] = Field(default_factory=list)


class HumanizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, description="Input text to rewrite.")
    tone: Literal["natural", "casual", "professional", "academic"] = "natural"
    strength: Literal["light", "medium", "strong"] = "medium"

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return sanitize_text_input(value)


class HumanizeResponse(BaseModel):
    humanized_text: str
    before_check: CheckResponse
    after_check: CheckResponse
    notes: list[str] = Field(default_factory=list)


class CapabilitiesResponse(BaseModel):
    detector: Literal["not_installed", "loading", "ready", "error"]
    humanizer: bool
    web_search: bool


class VisitResponse(BaseModel):
    recorded: bool


class DailyStatsPoint(BaseModel):
    date: str
    visits: int
    unique_visitors: int
    checks: int
    humanizes: int
    plagiarism_checks: int = 0
    tokens_in: int = 0
    tokens_out: int = 0


class StatsResponse(BaseModel):
    total_visits: int
    unique_visitors_total: int
    unique_visitors_today: int
    unique_visitors_7d: int
    total_checks: int
    total_humanizes: int
    total_plagiarism_checks: int = 0
    mode_breakdown: dict[str, int]
    avg_score_reduction: float | None
    tokens_in_total: int = 0   # DeepSeek prompt tokens spent on humanize requests
    tokens_out_total: int = 0  # DeepSeek completion tokens
    daily_series: list[DailyStatsPoint]


# --- Plagiarism & similarity checker ---------------------------------------

MAX_REFERENCE_LENGTH = 100_000
MAX_REFERENCES = 3


class ReferenceDocument(BaseModel):
    name: str = Field(default="Reference text", max_length=120)
    text: str = Field(..., min_length=1, max_length=MAX_REFERENCE_LENGTH)

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return sanitize_text_input(value)

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        try:
            cleaned = " ".join(sanitize_text_input(value).split())
        except ValueError:
            cleaned = ""
        return cleaned or "Reference text"


class PlagiarismRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, description="Essay to check.")
    references: list[ReferenceDocument] = Field(default_factory=list, max_length=MAX_REFERENCES)
    search_web: bool = False

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return sanitize_text_input(value)


class SentenceMatch(BaseModel):
    source_id: str
    similarity: float = Field(..., ge=0.0, le=100.0)
    matched_text: str


class PlagiarismSentence(BaseModel):
    index: int
    paragraph: int
    text: str
    match_type: Literal["none", "partial", "near", "exact"]
    similarity: float = Field(..., ge=0.0, le=100.0)
    matches: list[SentenceMatch] = Field(default_factory=list)


class PlagiarismSource(BaseModel):
    id: str
    type: Literal["reference", "web"]
    name: str
    url: str | None = None
    matched_sentences: int
    percent: float = Field(..., ge=0.0, le=100.0)


class PlagiarismResponse(BaseModel):
    similarity_percent: float = Field(..., ge=0.0, le=100.0)
    verdict: Literal["Original", "Some Overlap", "High Similarity"]
    word_count: int
    matched_word_count: int
    sentence_count: int
    sources: list[PlagiarismSource]
    sentences: list[PlagiarismSentence]
    web_search_used: bool
    web_queries: int
    warnings: list[str] = Field(default_factory=list)


# --- Contact form ------------------------------------------------------------------

_EMAIL_RE = r"^[^@\s<>]{1,64}@[^@\s<>]{1,190}\.[A-Za-z]{2,24}$"


class ContactRequest(BaseModel):
    name: str = Field(default="", max_length=100)
    email: str = Field(default="", max_length=254, description="Optional, only needed for a reply.")
    message: str = Field(..., min_length=10, max_length=5000)
    # Honeypot: hidden from people, often filled in by spam bots. Non-empty = silently dropped.
    website: str = Field(default="", max_length=200)

    @field_validator("message")
    @classmethod
    def clean_message(cls, value: str) -> str:
        cleaned = sanitize_text_input(value)
        if len(cleaned) < 10:
            raise ValueError("Please write at least 10 characters.")
        return cleaned

    @field_validator("name")
    @classmethod
    def clean_name(cls, value: str) -> str:
        try:
            return " ".join(sanitize_text_input(value).split())
        except ValueError:
            return ""

    @field_validator("email")
    @classmethod
    def clean_email(cls, value: str) -> str:
        cleaned = value.strip()
        if cleaned and not re.match(_EMAIL_RE, cleaned):
            raise ValueError("Enter a valid email address, or leave it empty.")
        return cleaned.lower()


class ContactResponse(BaseModel):
    received: bool
