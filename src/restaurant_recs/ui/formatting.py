"""Text helpers for the Streamlit UI and the web API. Pure functions, so they're easy
to test, and both front ends show the same wording.

Everything from the dataset or the LLM is shown as plain text: `plain` escapes
markdown, LaTeX and bare links (E4.20, E4.21). Streamlit already escapes HTML unless
unsafe_allow_html=True, which this app never uses.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence

from restaurant_recs.config import Settings
from restaurant_recs.models import (
    BudgetTier,
    FallbackReason,
    RecommendationResult,
    Restaurant,
    UserPreferences,
)

# Shown as chips in the form, as in the design; the rest go in "More cuisines".
FEATURED_CUISINES = ("South Indian", "North Indian", "Chinese", "Cafe", "Biryani", "Desserts")

_MARKDOWN_CHARS = re.compile(r"([\\`*_{}\[\]()#+\-.!|<>~$:])")
_LINK_START = re.compile(r"(?i)\b(https?)(://)|\b(www)(\.)")
_ZERO_WIDTH_SPACE = "​"


def plain(text: str | None) -> str:
    """Make text safe to pass to st.markdown: shown exactly as written, never formatted."""
    if not text:
        return ""
    # Break "https://" and "www." with an invisible space so they aren't auto-linked.
    text = _LINK_START.sub(
        lambda m: (
            f"{m[1]}{_ZERO_WIDTH_SPACE}{m[2]}" if m[1] else f"{m[3]}{_ZERO_WIDTH_SPACE}{m[4]}"
        ),
        text,
    )
    return _MARKDOWN_CHARS.sub(r"\\\1", text)


def rating_text(r: Restaurant) -> str:
    """'★ 4.3 (1,520 votes)'; 'Not yet rated' when there's no rating (E4.10, E4.12)."""
    if r.rating is None:
        return "Not yet rated"
    if r.votes == 0:
        return f"★ {r.rating:.1f} (no votes)"
    noun = "vote" if r.votes == 1 else "votes"
    return f"★ {r.rating:.1f} ({r.votes:,} {noun})"


def cost_text(r: Restaurant) -> str:
    """'₹900 for two', or 'Cost not available' (E4.11)."""
    return f"₹{r.cost_for_two:,} for two" if r.cost_for_two else "Cost not available"


def details_text(r: Restaurant) -> str:
    """'Casual Dining · Indiranagar · Table booking · Online orders'."""
    parts = [*r.rest_types[:2], r.location]
    if r.book_table:
        parts.append("Table booking")
    if r.online_order:
        parts.append("Online orders")
    return " · ".join(parts)


def join_dot(items: Iterable[str]) -> str:
    return " · ".join(items)


def budget_label(tier: BudgetTier | None, settings: Settings) -> str:
    low, medium = settings.budget_low_max, settings.budget_medium_max
    return {
        None: "Any",
        "low": f"Low (up to ₹{low:,})",
        "medium": f"Medium (₹{low + 1:,}–{medium:,})",
        "high": f"High (over ₹{medium:,})",
    }[tier]


def fallback_notice(reason: FallbackReason) -> str:
    """Shown when the cards use templated text instead of the LLM's (E4.17)."""
    if reason == "rate_limit":
        return (
            "High demand right now, so AI explanations are unavailable. These picks are "
            "ranked by rating and popularity. Try again in a minute for AI explanations."
        )
    return (
        "AI explanations are unavailable right now, so these picks are ranked by rating "
        "and popularity, with a short summary of each from the data."
    )


def loosen_suggestions(prefs: UserPreferences) -> list[str]:
    """What the user could change when nothing matched (E4.16)."""
    tips = []
    if prefs.min_rating > 3.0:
        tips.append("lower the minimum rating")
    if prefs.budget:
        tips.append("set the budget to Any")
    if prefs.cuisines:
        tips.append("remove a cuisine or choose a more common one")
    tips.append("try a nearby, busier neighbourhood")
    return tips


def filters_summary(prefs: UserPreferences, settings: Settings) -> list[tuple[str, str]]:
    """The submitted preferences as (label, value) rows for "How we picked these"."""
    return [
        ("Location", prefs.location),
        ("Budget", budget_label(prefs.budget, settings)),
        ("Cuisines", ", ".join(prefs.cuisines) or "Any"),
        ("Minimum rating", f"{prefs.min_rating:.1f}" if prefs.min_rating else "Any"),
        ("Additional preferences", prefs.extras or "None"),
    ]


def ranking_text(result: RecommendationResult, settings: Settings) -> str:
    """The "How we picked these" line on who ranked the list, how long it took, and
    whether the answer was reused from the cache."""
    if not result.model:
        return f"AI ranking unavailable ({result.fallback_reason})."
    usage = result.usage
    tokens = (
        f", {usage.prompt_tokens:,} tokens in / {usage.completion_tokens:,} out"
        if usage and usage.prompt_tokens and usage.completion_tokens
        else ""
    )
    if result.cached:
        timing = (
            f"; reused from an identical request in the last "
            f"{settings.cache_ttl_seconds / 60:.0f} minutes"
        )
    else:
        timing = f" in {result.latency_ms / 1000:.1f} s{tokens}"
    return (
        f"Ranked by {result.model} (reasoning effort {settings.llm_reasoning_effort}, "
        f"prompt {result.prompt_version}){timing}."
    )


def bullet_list(items: Sequence[str]) -> str:
    return "\n".join(f"- {plain(item)}" for item in items)
