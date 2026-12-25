"""Recommendation orchestration (architecture §5.7, §5.8).

retrieve -> (nothing found: stop, no LLM) -> build prompt -> LLM ranks -> validate ids
-> drop picks whose text is about another candidate -> join facts from the dataset ->
top up if short. If the LLM fails, the top candidates by pre-score are shown with
explanations built from the data.

Repeat questions are answered from an in-memory cache (cache.py), and every request
writes one JSON log line (`recommendation {...}`) for monitoring (architecture §10).

Manual check: python scripts/try_recommend.py
"""

from __future__ import annotations

import json
import logging
import re
import time
from collections.abc import Iterable, Sequence
from functools import lru_cache
from typing import Protocol

from restaurant_recs import repository
from restaurant_recs.cache import ResponseCache, cache_key
from restaurant_recs.config import Settings, get_settings
from restaurant_recs.extras import parse_extras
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


_QUOTES = str.maketrans({"\u2019": "'", "\u2018": "'"})


def _normalise(text: str) -> str:
    return " ".join(text.translate(_QUOTES).split())


def named_restaurants(text: str, names: Iterable[str]) -> set[str]:
    """The names from `names` that `text` mentions, normalised.

    Whole words and case-sensitive (names are proper nouns, so "a quiet cafe" doesn't
    match a place called "Cafe"). A name found only inside a longer one ("Toit" in
    "Toit Brewpub") doesn't count.
    """
    text = _normalise(text)
    spans = []
    for name in {_normalise(n) for n in names if n.strip()}:
        pattern = rf"(?<!\w){re.escape(name)}(?!\w)"
        spans += [(m.start(), m.end(), name) for m in re.finditer(pattern, text)]
    return {
        name
        for start, end, name in spans
        if not any(s <= start and end <= e and e - s > end - start for s, e, _ in spans)
    }


def is_about_another(text: str, own_name: str, candidate_names: Iterable[str]) -> bool:
    """True when `text` names another candidate but never this restaurant: the model
    joined one restaurant's id to another's explanation (seen live: Onesta's card
    carried Django's text). Text that names no candidate at all is accepted."""
    found = named_restaurants(text, [*candidate_names, own_name])
    return bool(found) and _normalise(own_name) not in found


def check_explanations(
    kept: Sequence[tuple[str, RankedPick]],
    by_id: dict[str, Restaurant],
    candidate_names: Sequence[str],
) -> tuple[list[tuple[str, RankedPick]], list[str]]:
    """Split validated picks into (usable, ids whose text is about another candidate)."""
    usable, mismatched = [], []
    for restaurant_id, pick in kept:
        text = f"{pick.explanation}\n{pick.caveats or ''}"
        if is_about_another(text, by_id[restaurant_id].name, candidate_names):
            mismatched.append(restaurant_id)
        else:
            usable.append((restaurant_id, pick))
    return usable, mismatched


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
        cache: ResponseCache | None = None,
        data_version: str | None = None,
    ) -> None:
        """`cache` defaults to one built from the settings (None when switched off).
        `data_version` goes into the cache key; it defaults to the data build id when the
        real data is used."""
        self.settings = settings or get_settings()
        self.system_prompt = load_system_prompt(self.settings)  # fail at start-up (E3.07)
        if retriever is None:
            retriever = get_retriever()
            data_version = data_version or repository.load_lookups().get("build_id")
        self.retriever = retriever
        self.ranker = ranker or GroqRanker(self.settings)
        self.cache = cache if cache is not None else ResponseCache.from_settings(self.settings)
        self.data_version = data_version

    def recommend(self, prefs: UserPreferences) -> RecommendationResult:
        """Raises InvalidPreferenceError for an unknown location or cuisine; every LLM
        problem is handled here and shows up as `fallback_reason`."""
        started = time.perf_counter()
        key = cache_key(prefs, self.settings, self.data_version) if self.cache is not None else None
        if key is not None and (hit := self.cache.get(key)) is not None:
            result = hit.model_copy(
                update={"cached": True, "latency_ms": round((time.perf_counter() - started) * 1000)}
            )
            self._log(result, prefs, request_id=None)
            return result

        retrieval = self.retriever.retrieve(prefs)
        common = {
            "relaxations": retrieval.relaxations,
            "candidate_count": retrieval.total_matched,
            "prompt_version": self.settings.prompt_version,
        }

        def elapsed() -> int:
            return round((time.perf_counter() - started) * 1000)

        if retrieval.is_empty:  # nothing to rank: never call the LLM (E2.29)
            result = RecommendationResult(
                recommendations=[], summary=None, model=None, latency_ms=elapsed(), **common
            )
            self._log(result, prefs, request_id=None)
            return result

        restaurants = retrieval.restaurants  # best pre-score first
        message = build_user_message(
            retrieval.preferences, retrieval.candidates, retrieval.relaxations, self.settings
        )
        top_n = message.top_n
        by_id = {r.restaurant_id: r for r in restaurants}
        candidate_names = [by_id[i].name for i in message.candidate_ids]

        try:
            response = self.ranker.rank(self.system_prompt, message)
            kept, dropped = validate_picks(
                response.recommendation.picks, message.candidate_ids, top_n
            )
            if dropped:
                log.warning("Dropped %d unknown restaurant ids: %s", len(dropped), dropped)
            kept, mismatched = check_explanations(kept, by_id, candidate_names)
            if mismatched:
                log.warning(
                    "Dropped %d picks whose text is about another restaurant: %s",
                    len(mismatched),
                    mismatched,
                )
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

        summary = _clean(response.recommendation.summary)  # E3.19
        shown = {_normalise(r.restaurant.name) for r in recommendations}
        if summary and (off_page := named_restaurants(summary, candidate_names) - shown):
            # A summary praising a place that isn't on the page would mislead.
            log.warning("Dropped the summary: it names restaurants not shown: %s", off_page)
            summary = None

        result = RecommendationResult(
            recommendations=recommendations,
            summary=summary,
            model=response.model,
            dropped_ids=dropped,
            mismatched_ids=mismatched,
            usage=response.usage,
            candidates_sent=len(message.candidate_ids),
            latency_ms=elapsed(),
            **common,
        )
        if key is not None:
            self.cache.put(key, result)  # fallback and empty results are never stored
        self._log(result, prefs, request_id=response.request_id)
        return result

    def _log(
        self, result: RecommendationResult, prefs: UserPreferences, request_id: str | None
    ) -> None:
        log.info("recommendation %s", json.dumps(self.log_record(result, prefs, request_id)))

    def log_record(
        self, result: RecommendationResult, prefs: UserPreferences, request_id: str | None
    ) -> dict:
        """One structured record per request (architecture §10).

        The extras text may hold personal details ("for my wife's birthday"), so only its
        length and the signals read from it are logged (E6.10). Nothing from the settings
        is logged, so the API key can't leak (E6.11). Missing values are null (E6.12).
        """
        usage = result.usage
        return {
            "location": prefs.location,
            "budget": prefs.budget,
            "cuisines": prefs.cuisines,
            "min_rating": prefs.min_rating,
            "top_n": prefs.top_n,
            "extras_chars": len(prefs.extras),
            "extras_signals": sorted(str(s) for s in parse_extras(prefs.extras)),
            "candidate_count": result.candidate_count,
            "candidates_sent": result.candidates_sent,
            "relaxations": result.relaxations,
            "picks": len(result.recommendations),
            "llm_picks": sum(r.source == "llm" for r in result.recommendations),
            "prompt_version": result.prompt_version,
            "model": result.model,
            "effort": self.settings.llm_reasoning_effort,
            "fallback_reason": result.fallback_reason,
            "dropped_ids": result.dropped_ids,
            "mismatched_ids": result.mismatched_ids,
            "tokens_in": usage.prompt_tokens if usage else None,
            "tokens_out": usage.completion_tokens if usage else None,
            "reasoning_tokens": usage.reasoning_tokens if usage else None,
            "latency_ms": result.latency_ms,
            "cached": result.cached,
            "request_id": request_id,
        }


@lru_cache(maxsize=1)
def get_recommender() -> Recommender:
    return Recommender()


def recommend(prefs: UserPreferences) -> RecommendationResult:
    return get_recommender().recommend(prefs)
