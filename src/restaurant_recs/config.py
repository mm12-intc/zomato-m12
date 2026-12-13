"""Application settings, loaded from environment variables and an optional .env file."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

Effort = Literal["low", "medium", "high", "xhigh", "max"]


class Settings(BaseSettings):
    """All tunable settings. Field names map to upper-case env vars (llm_model -> LLM_MODEL)."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # LLM
    llm_model: str = "claude-opus-5-5"
    llm_effort: Effort = "medium"
    llm_timeout_seconds: float = Field(60.0, gt=0)

    # Budget tiers: cost for two, in INR
    budget_low_max: int = Field(500, gt=0)
    budget_medium_max: int = Field(1200, gt=0)

    # Retrieval
    min_candidates: int = Field(8, ge=1)
    top_k_candidates: int = Field(20, ge=1)
    default_top_n: int = Field(5, ge=1, le=10)

    # Paths and prompt
    data_dir: Path = PROJECT_ROOT / "data"
    prompts_dir: Path = PROJECT_ROOT / "prompts"
    prompt_version: str = "system_v1"

    @field_validator("data_dir", "prompts_dir")
    @classmethod
    def _resolve_from_project_root(cls, value: Path) -> Path:
        # Relative paths in .env are relative to the project, not the shell's current folder.
        return value if value.is_absolute() else (PROJECT_ROOT / value).resolve()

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
    def system_prompt_path(self) -> Path:
        return self.prompts_dir / f"{self.prompt_version}.txt"


@lru_cache
def get_settings() -> Settings:
    """Return the settings, read once per process."""
    return Settings()
