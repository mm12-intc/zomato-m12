"""Settings tests: defaults, env overrides and validation (edge cases E0.08, E0.09)."""

import pytest
from pydantic import ValidationError

from restaurant_recs.config import PROJECT_ROOT, Settings


def make_settings(**overrides) -> Settings:
    # _env_file=None ignores any local .env so tests see only the defaults and overrides.
    return Settings(_env_file=None, **overrides)


def test_defaults_without_env_file():
    s = make_settings()
    assert s.llm_model == "openai/gpt-oss-120b"
    assert s.llm_reasoning_effort == "medium"
    assert (s.budget_low_max, s.budget_medium_max) == (300, 600)
    assert (s.min_candidates, s.top_k_candidates, s.default_top_n) == (8, 20, 5)
    assert s.data_dir == PROJECT_ROOT / "data"
    assert s.processed_dir == PROJECT_ROOT / "data" / "processed"
    assert s.system_prompt_path == PROJECT_ROOT / "prompts" / "system_v1.txt"


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_REASONING_EFFORT", "low")
    monkeypatch.setenv("BUDGET_LOW_MAX", "250")
    s = make_settings()
    assert s.llm_reasoning_effort == "low"
    assert s.budget_low_max == 250


def test_api_key_read_from_env_and_kept_secret(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_not_a_real_key")
    s = make_settings()
    assert s.groq_api_key.get_secret_value() == "gsk_test_not_a_real_key"
    assert "gsk_test_not_a_real_key" not in repr(s)  # never leaks into logs (E6.11)
    assert "gsk_test_not_a_real_key" not in str(s.model_dump())


def test_api_key_optional(monkeypatch):
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    assert make_settings().groq_api_key is None


def test_blank_api_key_treated_as_missing(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "  ")
    assert make_settings().groq_api_key is None


def test_relative_data_dir_resolves_from_project_root(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)  # the shell's folder must not matter
    s = make_settings(data_dir="mydata")
    assert s.data_dir == (PROJECT_ROOT / "mydata").resolve()


def test_absolute_data_dir_kept(tmp_path):
    s = make_settings(data_dir=tmp_path)
    assert s.data_dir == tmp_path


@pytest.mark.parametrize(
    "overrides",
    [
        {"budget_low_max": 600, "budget_medium_max": 600},
        {"budget_low_max": 700, "budget_medium_max": 600},
        {"top_k_candidates": 3, "default_top_n": 5},
        {"min_candidates": 25, "top_k_candidates": 20},
        {"min_candidates": 0},
        {"default_top_n": 11},
        {"llm_reasoning_effort": "turbo"},
        {"llm_reasoning_effort": "max"},
        {"llm_timeout_seconds": 0},
    ],
)
def test_invalid_settings_rejected(overrides):
    with pytest.raises(ValidationError):
        make_settings(**overrides)
