from functools import lru_cache
from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or .env."""

    deepseek_api_key: SecretStr = SecretStr("")
    deepseek_base_url: str = "https://api.deepseek.com"
    deepseek_model: str = "deepseek-chat"
    # Neural AI-text detector (Hugging Face model id). Pin HF_DETECTOR_REVISION to a commit for
    # reproducible deploys. DETECTOR_THREADS=0 uses half the CPU cores, leaving room for other apps.
    hf_detector_model: str = "desklib/ai-text-detector-v1.01"
    hf_detector_revision: str = ""
    detector_threads: int = Field(default=0, ge=0, le=64)
    cors_origins: str = "http://localhost:5173,http://127.0.0.1:5173"
    enable_docs: bool = False

    # MongoDB analytics (local by default; switch to Atlas mongodb+srv:// in .env).
    # The database can be shared by several websites: every event is stored in the shared
    # "usage_events" collection tagged with SITE_ID, and all stats are filtered by it.
    mongodb_uri: SecretStr = SecretStr("mongodb://localhost:27017")
    mongodb_db_name: str = "analytics"
    site_id: str = Field(default="humanizer", pattern=r"^[a-z0-9][a-z0-9_-]{0,39}$")
    admin_stats_token: SecretStr = SecretStr("")
    analytics_salt: SecretStr = SecretStr("")

    # Number of reverse proxies in front of the API (nginx, Cloudflare, ...) whose
    # X-Forwarded-For entries can be trusted. 0 = use the direct socket peer address.
    trusted_proxy_count: int = Field(default=0, ge=0, le=5)

    # Plagiarism checker web search (Tavily Search API, https://tavily.com). Empty key disables it.
    tavily_api_key: SecretStr = SecretStr("")
    # Spending guard for the rewriting API: most tokens the humanizer may use per UTC day, counted
    # in this process (it restarts at zero when the service restarts). 0 turns the guard off.
    humanize_daily_token_cap: int = Field(default=5_000_000, ge=0)
    plagiarism_max_web_queries: int = Field(default=16, ge=1, le=40)

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    @field_validator("deepseek_base_url")
    @classmethod
    def validate_https_base_url(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith("https://"):
            raise ValueError("DEEPSEEK_BASE_URL must use https://")
        return cleaned

    @field_validator("mongodb_uri")
    @classmethod
    def validate_mongodb_uri(cls, value: SecretStr) -> SecretStr:
        raw = value.get_secret_value().strip()
        if raw and not (raw.startswith("mongodb://") or raw.startswith("mongodb+srv://")):
            raise ValueError("MONGODB_URI must start with mongodb:// or mongodb+srv://")
        return SecretStr(raw)

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
