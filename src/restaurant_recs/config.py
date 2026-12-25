"""Application settings, loaded from environment variables and an optional .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Reasoning effort values accepted by Groq's gpt-oss and qwen reasoning models.
ReasoningEffort = Literal["low", "medium", "high"]


class Settings(BaseSettings):
    """All tunable settings. Field names map to upper-case env vars (llm_model -> LLM_MODEL)."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM (Groq). The key is read from the GROQ_API_KEY environment variable or .env.
    # SecretStr keeps it out of logs and error messages.
    groq_api_key: SecretStr | None = None
    # Chosen in Phase 5 from the scenario eval (architecture §8): passed more scenarios
    # than gpt-oss-120b and answered in about half the time.
    llm_model: str = "openai/gpt-oss-20b"
    llm_reasoning_effort: ReasoningEffort = "medium"
    llm_timeout_seconds: float = Field(60.0, gt=0)
    # Extra tries when Groq rejects the model's JSON (a 400 that depends on the sampled
    # output, so asking again usually works). The SDK's own retries don't cover it.
    llm_generation_retries: int = Field(1, ge=0)
    llm_max_retries: int = Field(2, ge=0, le=5)  # the SDK's own retries on 429 / 5xx
    # Reasoning tokens count toward this cap, so it must leave room for them (E3.29).
    llm_max_completion_tokens: int = Field(4000, ge=500)
    # Characters of candidate data in one prompt (about 3.5 characters per token).
    # Keeps a request under Groq's per-minute token limit; 8,000 on the free tier.
    prompt_char_budget: int = Field(12000, ge=2000)

    # Budget tiers: cost for two, in INR
    budget_low_max: int = Field(300, gt=0)
    budget_medium_max: int = Field(600, gt=0)

    # Retrieval
    min_candidates: int = Field(8, ge=1)
    top_k_candidates: int = Field(20, ge=1)
    default_top_n: int = Field(5, ge=1, le=10)

    # Response cache (architecture §9): the same question within the TTL reuses the
    # answer instead of calling the LLM again. CACHE_TTL_SECONDS=0 switches it off.
    cache_ttl_seconds: float = Field(600.0, ge=0)
    cache_max_entries: int = Field(256, ge=0)

    # Source dataset. The revision is pinned so an upstream change can't silently alter
    # the data; update it on purpose after checking the new version.
    dataset_name: str = "ManikaSaini/zomato-restaurant-recommendation"
    dataset_revision: str | None = "5738e9eda2fad49ad51c6e0ed26e761d9b947133"
    # Hugging Face download cache. None = the library default (~/.cache/huggingface),
    # which is outside OneDrive and avoids Windows long-path problems.
    hf_cache_dir: Path | None = None

    # Paths and prompt
    data_dir: Path = PROJECT_ROOT / "data"
    prompts_dir: Path = PROJECT_ROOT / "prompts"
    prompt_version: str = "system_v2"

    # Web API only (Documents/deployment.md §3.7): when set, /api/recommend needs this
    # code in the X-Access-Code header, so a public URL can't spend the Groq quota.
    access_code: SecretStr | None = None

    @field_validator("groq_api_key", "access_code", mode="before")
    @classmethod
    def _blank_key_is_missing(cls, value: object) -> object:
        # `GROQ_API_KEY=` copied from .env.example means "not set", not an empty key.
        return None if isinstance(value, str) and not value.strip() else value

    @field_validator("data_dir", "prompts_dir", "hf_cache_dir")
    @classmethod
    def _resolve_from_project_root(cls, value: Path | None) -> Path | None:
        # Relative paths in .env are relative to the project, not the shell's current folder.
        if value is None or value.is_absolute():
            return value
        return (PROJECT_ROOT / value).resolve()

    @model_validator(mode="after")
    def _check_consistency(self) -> "Settings":
        if self.budget_low_max >= self.budget_medium_max:
            raise ValueError(
                f"BUDGET_LOW_MAX ({self.budget_low_max}) must be less than "
                f"BUDGET_MEDIUM_MAX ({self.budget_medium_max})"
            )
        if self.top_k_candidates < self.default_top_n:
            raise ValueError(
                f"TOP_K_CANDIDATES ({self.top_k_candidates}) must be at least "
                f"DEFAULT_TOP_N ({self.default_top_n})"
            )
        if self.min_candidates > self.top_k_candidates:
            raise ValueError(
                f"MIN_CANDIDATES ({self.min_candidates}) must not exceed "
                f"TOP_K_CANDIDATES ({self.top_k_candidates})"
            )
        return self

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def restaurants_path(self) -> Path:
        return self.processed_dir / "restaurants.parquet"

    @property
    def lookups_path(self) -> Path:
        return self.processed_dir / "lookups.json"

    @property
    def system_prompt_path(self) -> Path:
        return self.prompts_dir / f"{self.prompt_version}.txt"


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once per process."""
    return Settings()
