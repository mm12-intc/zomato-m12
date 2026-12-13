"""Settings tests: defaults, env overrides and validation (edge cases E0.08, E0.09)."""

import pytest
from pydantic import ValidationError

from restaurant_recs.config import PROJECT_ROOT, Settings


def make_settings(**overrides) -> Settings:
    # _env_file=None ignores any local .env so tests see only the defaults and overrides.
    return Settings(_env_file=None, **overrides)


def test_defaults_without_env_file():
    s = make_settings()
    assert s.llm_model == "claude-opus-5-5"
    assert s.llm_effort == "medium"
    assert (s.budget_low_max, s.budget_medium_max) == (500, 1200)
    assert (s.min_candidates, s.top_k_candidates, s.default_top_n) == (8, 20, 5)
    assert s.data_dir == PROJECT_ROOT / "data"
    assert s.processed_dir == PROJECT_ROOT / "data" / "processed"
    assert s.system_prompt_path == PROJECT_ROOT / "prompts" / "system_v1.txt"


def test_env_vars_override_defaults(monkeypatch):
    monkeypatch.setenv("LLM_EFFORT", "low")
    monkeypatch.setenv("BUDGET_LOW_MAX", "400")
    s = make_settings()
    assert s.llm_effort == "low"
    assert s.budget_low_max == 400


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
        {"budget_low_max": 1200, "budget_medium_max": 1200},
        {"budget_low_max": 1500, "budget_medium_max": 1200},
        {"top_k_candidates": 3, "default_top_n": 5},
        {"min_candidates": 25, "top_k_candidates": 20},
        {"min_candidates": 0},
        {"default_top_n": 11},
        {"llm_effort": "turbo"},
        {"llm_timeout_seconds": 0},
    ],
)
def test_invalid_settings_rejected(overrides):
    with pytest.raises(ValidationError):
        make_settings(**overrides)
