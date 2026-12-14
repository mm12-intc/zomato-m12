"""Recommendation orchestration (architecture §5.7, §5.8).

retrieve -> (nothing found: stop, no LLM) -> build prompt -> LLM ranks -> validate ids
-> join facts from the dataset -> top up if short. If the LLM fails, the top
candidates by pre-score are shown with explanations built from the data.

Manual check: python scripts/try_recommend.py
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from functools import lru_cache
from typing import Protocol

from restaurant_recs.config import Settings, get_settings
from restaurant_recs.llm import GroqRanker, LLMResponse, LLMUnavailable
from restaurant_recs.models import (
    RankedPick,
    Recommendation,
    RecommendationResult,
    Restaurant,
    UserPreferences,
)
from restaurant_recs.prompting import UserMessage, build_user_message, load_system_prompt
from restaurant_recs.retrieval import Retriever, get_retriever

log = logging.getLogger(__name__)


class Ranker(Protocol):
    def rank(self, system_prompt: str, message: UserMessage) -> LLMResponse: ...


# ---------------------------------------------------------------------- templated text


def _join_words(items: Sequence[str]) -> str:
    items = list(items)
    if len(items) <= 1:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def describe(r: Restaurant) -> str:
    """Explanation built only from data, e.g. "Rated 4.3 from 1,520 votes, ₹900 for two,
    serves Italian and Pizza." Used when the LLM is unavailable (§5.8)."""
    parts = [
        f"Rated {r.rating:.1f} from {r.votes:,} votes"
        if r.rating is not None
        else "New on Zomato, not rated yet"
    ]
    if r.cost_for_two is not None:
        parts.append(f"₹{r.cost_for_two:,} for two")
    if r.cuisines:
        parts.append(f"serves {_join_words(r.cuisines[:3])}")
    text = ", ".join(parts) + "."
    services = [
        name
        for name, on in (("online orders", r.online_order), ("table bookings", r.book_table))
        if on
    ]
    if services:
        text += f" Takes {_join_words(services)}."
    return text


# ---------------------------------------------------------------------- validation


def validate_picks(
    picks: Sequence[RankedPick], allowed_ids: Sequence[str], top_n: int
) -> tuple[list[tuple[str, RankedPick]], list[str]]:
    """Keep picks whose id is a candidate, first occurrence only, at most `top_n`.

    Returns (kept as (canonical id, pick), dropped unknown ids). The list order is the
    ranking; the model's own numbering is never used (E3.10-E3.14).
    """
    canonical = {i.strip().casefold(): i for i in allowed_ids}
    kept: list[tuple[str, RankedPick]] = []
    seen: set[str] = set()
    dropped: list[str] = []
    for pick in picks:
        restaurant_id = canonical.get(pick.restaurant_id.strip().casefold())  # E3.11
        if restaurant_id is None:
            dropped.append(pick.restaurant_id)
        elif restaurant_id not in seen and len(kept) < top_n:
            seen.add(restaurant_id)
            kept.append((restaurant_id, pick))
    return kept, dropped


def _clean(text: str | None) -> str | None:
    text = (text or "").strip()
    return text or None


# ---------------------------------------------------------------------- recommender


class Recommender:
    def __init__(
        self,
        retriever: Retriever | None = None,
        ranker: Ranker | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.system_prompt = load_system_prompt(self.settings)  # fail at start-up (E3.07)
        self.retriever = retriever or get_retriever()
        self.ranker = ranker or GroqRanker(self.settings)

    def recommend(self, prefs: UserPreferences) -> RecommendationResult:
        """Raises InvalidPreferenceError for an unknown location or cuisine; every LLM
        problem is handled here and shows up as `fallback_reason`."""
        started = time.perf_counter()
        retrieval = self.retriever.retrieve(prefs)
        common = {
            "relaxations": retrieval.relaxations,
            "candidate_count": retrieval.total_matched,
            "prompt_version": self.settings.prompt_version,
        }

        def elapsed() -> int:
            return round((time.perf_counter() - started) * 1000)

        if retrieval.is_empty:  # nothing to rank: never call the LLM (E2.29)
            return RecommendationResult(
                recommendations=[], summary=None, model=None, latency_ms=elapsed(), **common
            )

        restaurants = retrieval.restaurants  # best pre-score first
        message = build_user_message(
            retrieval.preferences, retrieval.candidates, retrieval.relaxations, self.settings
        )
        top_n = message.top_n

        try:
            response = self.ranker.rank(self.system_prompt, message)
            kept, dropped = validate_picks(
                response.recommendation.picks, message.candidate_ids, top_n
            )
            if dropped:
                log.warning("Dropped %d unknown restaurant ids: %s", len(dropped), dropped)
            if not kept:  # E3.16
                raise LLMUnavailable("invalid_output", "No usable picks", response.request_id)
        except LLMUnavailable as exc:
            recommendations = [
                Recommendation(rank=i, restaurant=r, explanation=describe(r), source="fallback")
                for i, r in enumerate(restaurants[:top_n], start=1)
            ]
            result = RecommendationResult(
                recommendations=recommendations,
                summary=None,
                model=None,
                fallback_reason=exc.reason,
                candidates_sent=len(message.candidate_ids),
                latency_ms=elapsed(),
                **common,
            )
            self._log(result, prefs, request_id=exc.request_id)
            return result

        by_id = {r.restaurant_id: r for r in restaurants}
        recommendations = [
            Recommendation(
                rank=i,
                restaurant=by_id[restaurant_id],  # facts from the dataset (§5.7 step 4)
                explanation=_clean(pick.explanation) or describe(by_id[restaurant_id]),  # E3.17
                caveats=_clean(pick.caveats),
                source="llm",
            )
            for i, (restaurant_id, pick) in enumerate(kept, start=1)
        ]
        chosen = {restaurant_id for restaurant_id, _ in kept}
        for r in restaurants:  # top up from the pre-score when short (E3.15)
            if len(recommendations) >= top_n:
                break
            if r.restaurant_id not in chosen:
                recommendations.append(
                    Recommendation(
                        rank=len(recommendations) + 1,
                        restaurant=r,
                        explanation=describe(r),
                        source="fallback",
                    )
                )

        result = RecommendationResult(
            recommendations=recommendations,
            summary=_clean(response.recommendation.summary),  # E3.19
            model=response.model,
            dropped_ids=dropped,
            usage=response.usage,
            candidates_sent=len(message.candidate_ids),
            latency_ms=elapsed(),
            **common,
        )
        self._log(result, prefs, request_id=response.request_id)
        return result

    def _log(self, result: RecommendationResult, prefs: UserPreferences, request_id: str | None):
        usage = result.usage
        log.info(
            "recommend location=%s matched=%d sent=%d picks=%d relaxations=%d prompt=%s "
            "model=%s effort=%s fallback=%s dropped=%d tokens_in=%s tokens_out=%s "
            "latency_ms=%d request=%s",
            prefs.location,
            result.candidate_count,
            result.candidates_sent,
            len(result.recommendations),
            len(result.relaxations),
            result.prompt_version,
            result.model or self.settings.llm_model,
            self.settings.llm_reasoning_effort,
            result.fallback_reason,
            len(result.dropped_ids),
            usage.prompt_tokens if usage else None,
            usage.completion_tokens if usage else None,
            result.latency_ms,
            request_id,
        )


@lru_cache(maxsize=1)
def get_recommender() -> Recommender:
    return Recommender()


def recommend(prefs: UserPreferences) -> RecommendationResult:
    return get_recommender().recommend(prefs)
