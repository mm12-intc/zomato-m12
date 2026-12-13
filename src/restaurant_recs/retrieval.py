"""Candidate retrieval: hard filters, relaxation and pre-scoring (architecture §5.3, §5.4).

Plain code narrows ~12k restaurants to at most `top_k_candidates` for the LLM to rank.
Nothing here calls the LLM, and nothing the user types in `extras` can change a filter.

Manual check:
    python -m restaurant_recs.retrieval --location Indiranagar --cuisine Italian \\
        --budget medium --min-rating 4
"""

from __future__ import annotations

import argparse
import difflib
import math
import sys
import time
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, replace
from functools import lru_cache

import numpy as np
import pandas as pd
from pydantic import ValidationError

from restaurant_recs import repository
from restaurant_recs.config import Settings, get_settings
from restaurant_recs.extras import Signal, match_ratio, parse_extras
from restaurant_recs.ingestion.cleaning import CUISINE_ALIASES, normalise_key
from restaurant_recs.models import Restaurant, UserPreferences

RATING_STEP = 0.5
RATING_FLOOR = 3.0
MAX_PER_CHAIN = 2  # E2.54: at most this many branches of one name in the candidates
W_RATING, W_VOTES, W_SOFT = 0.55, 0.25, 0.20

ALL_TIERS = ("low", "medium", "high")
WIDER_BUDGET: dict[str, tuple[str, ...]] = {  # E2.21-E2.23
    "low": ("low", "medium"),
    "medium": ALL_TIERS,
    "high": ("medium", "high"),
}

# Helper columns added by `prepare`; dropped again before candidates leave this module.
_LOC = "_location_key"
_CUISINES = "_cuisine_keys"
_AREAS = "_area_keys"
_NAME = "_name_key"
_HELPERS = (_LOC, _CUISINES, _AREAS, _NAME)


class InvalidPreferenceError(ValueError):
    """The preferences can't be matched against the data (unknown location or cuisine)."""


@dataclass(frozen=True)
class AppliedFilters:
    """The hard filters in force: the user's own, or as loosened by relaxation."""

    location: str
    zone: str | None = None  # set once the search has widened to the location's zone
    budget_tiers: tuple[str, ...] = ()  # empty = any budget
    min_rating: float = 0.0
    cuisines: tuple[str, ...] = ()  # empty = any cuisine
    cuisine_dropped: bool = False

    @property
    def include_unrated(self) -> bool:
        # E2.10: "NEW" restaurants only when the user set no minimum at all.
        return self.min_rating == 0


@dataclass
class RetrievalResult:
    candidates: pd.DataFrame  # restaurant columns plus `pre_score`, best first
    relaxations: list[str]  # readable, in the order applied
    total_matched: int  # rows passing the final filters, before the top-K cut
    signals: set[Signal]
    filters: AppliedFilters
    preferences: UserPreferences  # normalised spelling
    elapsed_ms: float = 0.0

    @property
    def is_empty(self) -> bool:
        return self.candidates.empty

    @property
    def restaurants(self) -> list[Restaurant]:
        return [repository.to_restaurant(row) for _, row in self.candidates.iterrows()]


# ---------------------------------------------------------------------- filtering


def _key(value: str) -> str:
    return normalise_key(value)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Add lower-cased lookup columns once, so each request only compares keys."""
    df = df.copy()
    df[_LOC] = df["location"].map(_key)
    df[_CUISINES] = df["cuisines"].map(lambda items: frozenset(_key(c) for c in items))
    df[_AREAS] = df["areas"].map(lambda items: frozenset(_key(a) for a in items))
    df[_NAME] = df["name"].map(_key)
    return df


def apply_hard_filters(df: pd.DataFrame, filters: AppliedFilters) -> pd.DataFrame:
    """Rows of a `prepare`d frame that pass every filter. Cheap column checks run first."""
    in_place = df[_LOC] == _key(filters.location)
    if filters.zone:
        zone = _key(filters.zone)
        in_place |= df[_AREAS].map(lambda areas: zone in areas)
    out = df[in_place]

    if filters.budget_tiers:  # a missing tier (no cost) never matches (E2.11)
        out = out[out["budget_tier"].isin(filters.budget_tiers)]

    if not filters.include_unrated:  # unrated rows have NaN, which fails >= (E2.10)
        out = out[out["rating"] >= filters.min_rating - 1e-9]

    if filters.cuisines and not filters.cuisine_dropped:
        wanted = frozenset(_key(c) for c in filters.cuisines)
        out = out[out[_CUISINES].map(lambda have: not have.isdisjoint(wanted))]

    return out


# ---------------------------------------------------------------------- relaxation


def _relax_budget(f: AppliedFilters, _: Retriever) -> tuple[AppliedFilters, str] | None:
    if len(f.budget_tiers) != 1:  # no budget, or already widened (E2.24)
        return None
    (tier,) = f.budget_tiers
    wider = WIDER_BUDGET[tier]
    return replace(f, budget_tiers=wider), f"Widened budget from {tier} to {' or '.join(wider)}"


def _relax_rating(f: AppliedFilters, _: Retriever) -> tuple[AppliedFilters, str] | None:
    if f.min_rating <= RATING_FLOOR:  # floor reached, or no minimum (E2.25)
        return None
    lower = max(RATING_FLOOR, round(f.min_rating - RATING_STEP, 1))  # 3.3 -> 3.0 (E2.26)
    message = f"Lowered minimum rating from {f.min_rating:.1f} to {lower:.1f}"
    return replace(f, min_rating=lower), message


def _relax_area(f: AppliedFilters, r: Retriever) -> tuple[AppliedFilters, str] | None:
    zone = r.home_zone(f.location)
    if not zone or f.zone or not r.zone_has_neighbours(f.location):  # E2.27
        return None
    message = f"Widened the search from {f.location} to nearby places in Zomato's {zone} area"
    return replace(f, zone=zone), message


def _relax_cuisine(f: AppliedFilters, _: Retriever) -> tuple[AppliedFilters, str] | None:
    if not f.cuisines or f.cuisine_dropped:  # E2.28
        return None
    message = (
        f"Dropped the cuisine filter ({', '.join(f.cuisines)}); "
        "places serving it are still ranked higher"
    )
    return replace(f, cuisine_dropped=True), message


RELAXATION_STEPS = (_relax_budget, _relax_rating, _relax_area, _relax_cuisine)


# ---------------------------------------------------------------------- scoring


def _min_max(values: pd.Series) -> pd.Series:
    """Scale to 0-1. NaN stays NaN; if every value is equal, all get 1.0 (E2.50, E2.51)."""
    low, high = values.min(), values.max()
    if pd.isna(low) or math.isclose(low, high):
        return values.where(values.isna(), 1.0)
    return (values - low) / (high - low)


def soft_match(df: pd.DataFrame, signals: Iterable[Signal], cuisines: Iterable[str]) -> pd.Series:
    """Share of soft terms each row meets: the extras signals, plus a dropped cuisine filter."""
    signals = list(signals)
    wanted = frozenset(_key(c) for c in cuisines)
    terms = len(signals) + (1 if wanted else 0)
    if terms == 0 or df.empty:
        return pd.Series(0.0, index=df.index)
    columns = ["rest_types", "listing_types", "cuisines", "online_order", "book_table"]
    records = df[columns].to_dict("records")
    signal_hits = np.array([match_ratio(row, signals) * len(signals) for row in records])
    cuisine_hits = (
        df[_CUISINES].map(lambda have: not have.isdisjoint(wanted)).to_numpy(dtype=float)
        if wanted
        else 0.0
    )
    return pd.Series((signal_hits + cuisine_hits) / terms, index=df.index)


def pre_score(
    df: pd.DataFrame, signals: Iterable[Signal], soft_cuisines: Iterable[str] = ()
) -> pd.Series:
    """0.55 x rating + 0.25 x log(votes) + 0.20 x soft match, each scaled 0-1 within `df`.

    Unrated rows get 0 for the rating term; they are also sorted after rated ones.
    """
    if df.empty:
        return pd.Series(dtype=float)
    rating = _min_max(df["rating"].astype(float)).fillna(0.0)
    votes = _min_max(np.log1p(df["votes"].astype(float))).fillna(0.0)
    soft = soft_match(df, signals, soft_cuisines)
    return (W_RATING * rating + W_VOTES * votes + W_SOFT * soft).round(6)


def rank(df: pd.DataFrame, top_k: int, per_chain: int = MAX_PER_CHAIN) -> pd.DataFrame:
    """Best first, with a fixed tiebreak (E2.53) and at most `per_chain` per name (E2.54)."""
    ordered = df.assign(_rated=df["rating"].notna()).sort_values(
        ["_rated", "pre_score", "votes", _NAME, "restaurant_id"],
        ascending=[False, False, False, True, True],
        kind="mergesort",
    )
    ordered = ordered[ordered.groupby(_NAME).cumcount() < per_chain]
    return ordered.drop(columns="_rated").head(top_k)


# ---------------------------------------------------------------------- retriever


class Retriever:
    """Holds the prepared data and lookup maps; `retrieve` is the per-request entry point."""

    def __init__(self, df: pd.DataFrame, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.df = prepare(df)
        self._locations = self._canonical(self.df["location"])
        self._cuisines = self._canonical(c for items in self.df["cuisines"] for c in items)
        for alias, canonical in CUISINE_ALIASES.items():
            if _key(canonical) in self._cuisines:
                self._cuisines.setdefault(alias, self._cuisines[_key(canonical)])
        self._zones = self._home_zones()
        locations_in_zone: dict[str, set[str]] = {}
        for loc_key, area_keys in zip(self.df[_LOC], self.df[_AREAS], strict=True):
            for area_key in area_keys:
                locations_in_zone.setdefault(area_key, set()).add(loc_key)
        # Locations whose zone also lists restaurants from somewhere else (E2.27).
        self._widenable = {
            loc for loc, zone in self._zones.items() if locations_in_zone[_key(zone)] - {loc}
        }

    @classmethod
    def from_repository(cls, settings: Settings | None = None) -> Retriever:
        return cls(repository.load_restaurants(), settings)

    @staticmethod
    def _canonical(values: Iterable[str]) -> dict[str, str]:
        """key -> most common spelling."""
        counts = Counter(values)
        result: dict[str, str] = {}
        for value, _ in counts.most_common():
            result.setdefault(_key(value), value)
        return result

    def _home_zones(self) -> dict[str, str]:
        """location key -> its Zomato zone: the zone of the same name if there is one,
        else the zone its restaurants are listed under most (ties: alphabetical)."""
        zone_names = self._canonical(a for items in self.df["areas"] for a in items)
        zones: dict[str, str] = {}
        for loc_key, group in self.df.groupby(_LOC):
            if loc_key in zone_names:
                zones[loc_key] = zone_names[loc_key]
                continue
            counts = Counter(a for items in group["areas"] for a in items)
            if counts:
                zones[loc_key] = min(counts, key=lambda a: (-counts[a], a))
        return zones

    @property
    def locations(self) -> list[str]:
        return sorted(self._locations.values(), key=str.casefold)

    @property
    def cuisines(self) -> list[str]:
        return sorted(set(self._cuisines.values()), key=str.casefold)

    def home_zone(self, location: str) -> str | None:
        return self._zones.get(_key(location))

    def zone_has_neighbours(self, location: str) -> bool:
        """Whether the location's zone lists any restaurant from another location."""
        return _key(location) in self._widenable

    def normalise(self, prefs: UserPreferences) -> UserPreferences:
        """Fix the spelling of location and cuisines to match the data, or reject them."""
        location = self._locations.get(_key(prefs.location))
        if location is None:  # E2.01
            close = difflib.get_close_matches(prefs.location, self.locations, n=1, cutoff=0.75)
            hint = f" Did you mean {close[0]}?" if close else ""
            raise InvalidPreferenceError(
                f"We only have Bangalore neighbourhoods, and '{prefs.location}' isn't one of "
                f"them. Please pick one from the list.{hint}"
            )
        unknown = [c for c in prefs.cuisines if _key(c) not in self._cuisines]
        if unknown:  # E2.05: reject
            raise InvalidPreferenceError(f"Unknown cuisine: {', '.join(unknown)}.")
        cuisines = list(dict.fromkeys(self._cuisines[_key(c)] for c in prefs.cuisines))
        return prefs.model_copy(update={"location": location, "cuisines": cuisines})

    def retrieve(self, prefs: UserPreferences) -> RetrievalResult:
        started = time.perf_counter()
        prefs = self.normalise(prefs)
        signals = parse_extras(prefs.extras)

        filters = AppliedFilters(
            location=prefs.location,
            budget_tiers=(prefs.budget,) if prefs.budget else (),
            min_rating=prefs.min_rating,
            cuisines=tuple(prefs.cuisines),
        )
        matched = apply_hard_filters(self.df, filters)
        relaxations: list[str] = []

        for step in RELAXATION_STEPS:
            if len(matched) >= self.settings.min_candidates:  # E2.20
                break
            relaxed = step(filters, self)
            if relaxed is None:
                continue
            filters, message = relaxed
            matched = apply_hard_filters(self.df, filters)
            relaxations.append(message)  # recorded even if it found nothing new (E2.29)

        soft_cuisines = filters.cuisines if filters.cuisine_dropped else ()
        scored = matched.assign(pre_score=pre_score(matched, signals, soft_cuisines))
        top = rank(scored, self.settings.top_k_candidates)

        return RetrievalResult(
            candidates=top.drop(columns=list(_HELPERS)).reset_index(drop=True),
            relaxations=relaxations,
            total_matched=len(matched),
            signals=signals,
            filters=filters,
            preferences=prefs,
            elapsed_ms=(time.perf_counter() - started) * 1000,
        )


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    """The shared retriever over the built data (loaded once per process)."""
    return Retriever.from_repository()


def retrieve(prefs: UserPreferences, retriever: Retriever | None = None) -> RetrievalResult:
    return (retriever or get_retriever()).retrieve(prefs)


# ---------------------------------------------------------------------- CLI


def _format_row(rank_no: int, row: pd.Series) -> str:
    rating = "New" if pd.isna(row["rating"]) else f"{row['rating']:.1f}"
    cost = "-" if pd.isna(row["cost_for_two"]) else f"₹{int(row['cost_for_two'])}"
    cuisines = ", ".join(row["cuisines"])
    cuisines = cuisines if len(cuisines) <= 38 else cuisines[:37] + "…"
    return (
        f"{rank_no:>2}. {row['name'][:32]:<32} {row['location'][:18]:<18} {rating:>4} "
        f"{int(row['votes']):>6} {cost:>6} {cuisines:<38} {row['pre_score']:.3f}"
    )


def main(argv: list[str] | None = None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Show the candidates retrieval would pass on.")
    parser.add_argument("--location", required=True)
    parser.add_argument("--cuisine", action="append", default=[], help="Repeat for several")
    parser.add_argument("--budget", choices=ALL_TIERS)
    parser.add_argument("--min-rating", type=float, default=0.0)
    parser.add_argument("--extras", default="")
    args = parser.parse_args(argv)

    try:
        prefs = UserPreferences(
            location=args.location,
            cuisines=args.cuisine,
            budget=args.budget,
            min_rating=args.min_rating,
            extras=args.extras,
        )
        loaded = time.perf_counter()
        retriever = get_retriever()
        load_ms = (time.perf_counter() - loaded) * 1000
        result = retriever.retrieve(prefs)
    except ValidationError as exc:
        for error in exc.errors():
            print(f"Invalid {'.'.join(map(str, error['loc']))}: {error['msg']}", file=sys.stderr)
        return 2
    except (InvalidPreferenceError, repository.DataNotBuiltError) as exc:
        print(exc, file=sys.stderr)
        return 2

    f = result.filters
    print(f"Location:    {f.location}" + (f" (+ {f.zone} area)" if f.zone else ""))
    print(f"Budget:      {' or '.join(f.budget_tiers) if f.budget_tiers else 'any'}")
    print(f"Min rating:  {f.min_rating:.1f}" + (" (unrated included)" if f.include_unrated else ""))
    cuisine_text = ", ".join(f.cuisines) or "any"
    print(
        f"Cuisines:    {cuisine_text}"
        + (" (dropped, now a preference)" if f.cuisine_dropped else "")
    )
    print(f"Signals:     {', '.join(sorted(result.signals)) or 'none'}")
    for message in result.relaxations:
        print(f"Relaxed:     {message}")
    print(f"Matched {result.total_matched}, showing {len(result.candidates)}.\n")

    if result.is_empty:
        print("No restaurants match, even after loosening every filter.")
    else:
        print(
            f"    {'Name':<32} {'Location':<18} {'Rate':>4} {'Votes':>6} {'Cost':>6} "
            f"{'Cuisines':<38} Score"
        )
        for i, (_, row) in enumerate(result.candidates.iterrows(), start=1):
            print(_format_row(i, row))

    print(f"\nRetrieval took {result.elapsed_ms:.1f} ms (data load {load_ms:.0f} ms).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
