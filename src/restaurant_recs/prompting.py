"""Prompt building (architecture §5.5).

The system prompt is a static, versioned file. The user message is built per request
from the preferences, the relaxations and the candidates, each inside its own tag.
All data goes through `to_json`, so names and reviews can't break the JSON or close a
tag early.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

import pandas as pd

from restaurant_recs.config import Settings, get_settings
from restaurant_recs.models import BudgetTier, UserPreferences

MAX_DISHES = 5
# Review detail, tried in order until the candidates fit the character budget (E3.04):
# (snippets per restaurant, characters per snippet).
REVIEW_LEVELS = ((3, 300), (2, 200), (1, 150), (0, 0))


class PromptNotFoundError(FileNotFoundError):
    """The configured system prompt file is missing or empty."""


def load_system_prompt(settings: Settings | None = None) -> str:
    """Read the system prompt for PROMPT_VERSION. Called at start-up so a bad
    version name fails at once, not on the first request (E3.07)."""
    settings = settings or get_settings()
    path = settings.system_prompt_path
    if not path.is_file():
        raise PromptNotFoundError(
            f"System prompt not found at {path}. "
            f"Check PROMPT_VERSION ({settings.prompt_version!r}) and PROMPTS_DIR."
        )
    text = path.read_text(encoding="utf-8").strip()
    if not text:
        raise PromptNotFoundError(f"System prompt {path} is empty.")
    return text


def to_json(value: Any) -> str:
    """Compact JSON that keeps non-ASCII readable (E3.02) and escapes < and > so data
    can never close a <tag> (E3.31). The escapes are still valid JSON."""
    text = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return text.replace("<", "\\u003c").replace(">", "\\u003e")


def budget_label(tier: BudgetTier | None, settings: Settings | None = None) -> str:
    settings = settings or get_settings()
    low, medium = settings.budget_low_max, settings.budget_medium_max
    labels = {
        "low": f"low (up to ₹{low:,} for two)",
        "medium": f"medium (₹{low + 1:,}–{medium:,} for two)",
        "high": f"high (over ₹{medium:,} for two)",
    }
    return labels[tier] if tier else "any"


def _none_if_missing(value: Any) -> Any:
    if isinstance(value, list):
        return value
    return None if pd.isna(value) else value


def candidate_record(row: pd.Series, reviews: int = 3, review_chars: int = 300) -> dict:
    """One candidate as sent to the LLM. Missing values become null (E3.03)."""
    rating = _none_if_missing(row["rating"])
    cost = _none_if_missing(row["cost_for_two"])
    return {
        "id": row["restaurant_id"],
        "name": row["name"],
        "location": row["location"],
        "cuisines": list(row["cuisines"]),
        "rating": None if rating is None else float(rating),
        "votes": int(row["votes"]),
        "cost_for_two": None if cost is None else int(cost),
        "rest_types": list(row["rest_types"]),
        "listing_types": list(row["listing_types"]),
        "online_order": bool(row["online_order"]),
        "book_table": bool(row["book_table"]),
        "top_dishes": list(row["top_dishes"])[:MAX_DISHES],
        "reviews": [text[:review_chars] for text in list(row["review_snippets"])[:reviews]],
    }


def _candidates_block(records: list[dict]) -> str:
    return "[\n" + ",\n".join(to_json(record) for record in records) + "\n]"


@dataclass(frozen=True)
class UserMessage:
    text: str
    candidate_ids: tuple[str, ...]  # exactly the candidates the LLM saw, best pre-score first
    top_n: int  # picks asked for: min(prefs.top_n, candidates sent) (E3.06)
    review_level: int  # index into REVIEW_LEVELS that fitted the budget


def build_user_message(
    prefs: UserPreferences,
    candidates: pd.DataFrame,
    relaxations: list[str],
    settings: Settings | None = None,
) -> UserMessage:
    """The per-request message. Shortens reviews, then drops the lowest-scored
    candidates, until the candidate data fits `prompt_char_budget` (E3.04)."""
    settings = settings or get_settings()
    if candidates.empty:
        raise ValueError("No candidates: the LLM must not be called (E2.29)")
    top_n = min(prefs.top_n, len(candidates))
    budget = settings.prompt_char_budget

    rows = [row for _, row in candidates.iterrows()]
    level = 0
    for reviews, chars in REVIEW_LEVELS:
        records = [candidate_record(row, reviews, chars) for row in rows]
        block = _candidates_block(records)
        if len(block) <= budget or level == len(REVIEW_LEVELS) - 1:
            break
        level += 1
    while len(block) > budget and len(records) > top_n:
        records.pop()  # lowest pre-score last
        block = _candidates_block(records)

    preferences = {
        "location": prefs.location,
        "budget": budget_label(prefs.budget, settings),
        "cuisines": prefs.cuisines or "any",
        "min_rating": prefs.min_rating or "any",
        "extras": prefs.extras,
    }
    text = (
        f"<preferences>\n{to_json(preferences)}\n</preferences>\n\n"
        f"<relaxations>\n{to_json(relaxations)}\n</relaxations>\n\n"  # [] when none (E3.05)
        f"<candidates>\n{block}\n</candidates>\n\n"
        f"Choose the best {top_n} restaurants for this user from the candidates and "
        "return them best first."
    )
    return UserMessage(
        text=text,
        candidate_ids=tuple(record["id"] for record in records),
        top_n=top_n,
        review_level=level,
    )
