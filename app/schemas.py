from typing import Literal
from pydantic import BaseModel, Field, field_validator
from app.security import sanitize_text_input

MAX_TEXT_LENGTH = 15000


class CheckRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, description="Text to analyze.")
    use_ml_detector: bool = Field(default=False, description="Whether to run the optional local ML detector.")

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return sanitize_text_input(value)


class SentenceAnalysis(BaseModel):
    text: str
    ai_score: float = Field(..., ge=0.0, le=100.0)
    label: Literal["low", "medium", "high"]
    reasons: list[str] = Field(default_factory=list)


class MetricsBreakdown(BaseModel):
    burstiness: float = Field(..., description="Normalized sentence-length variation score (0-100, higher is more human-like).")
    avg_sentence_length: float
    vocabulary_richness: float = Field(..., description="Unique word ratio percentage (0-100).")
    cliche_count: int
    matched_cliches: list[str] = Field(default_factory=list)
    sentence_count: int
    word_count: int
    ml_ai_probability: float | None = None


class CheckResponse(BaseModel):
    overall_score: float = Field(..., ge=0.0, le=100.0)
    verdict: Literal["Likely Human", "Mixed / Edited", "Likely AI"]
    metrics: MetricsBreakdown
    sentences: list[SentenceAnalysis]
    warnings: list[str] = Field(default_factory=list)


class HumanizeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_LENGTH, description="Input text to rewrite.")
    mode: Literal["fast", "cloud", "local"] = "fast"
    tone: Literal["natural", "casual", "professional", "academic"] = "natural"
    strength: Literal["light", "medium", "strong"] = "medium"
    use_ml_detector: bool = False

    @field_validator("text")
    @classmethod
    def clean_text(cls, value: str) -> str:
        return sanitize_text_input(value)


class HumanizeResponse(BaseModel):
    humanized_text: str
    mode_used: Literal["fast", "cloud", "local"]
    before_check: CheckResponse
    after_check: CheckResponse
    notes: list[str] = Field(default_factory=list)


class CapabilitiesResponse(BaseModel):
    fast: bool
    cloud: bool
    local: bool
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
