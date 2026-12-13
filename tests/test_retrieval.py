import hashlib

import pandas as pd
import pytest
from pydantic import ValidationError

from restaurant_recs.config import Settings
from restaurant_recs.extras import Signal
from restaurant_recs.models import UserPreferences
from restaurant_recs.retrieval import (
    AppliedFilters,
    InvalidPreferenceError,
    Retriever,
    apply_hard_filters,
    pre_score,
    prepare,
)

TIER = {150: "low", 450: "medium", 900: "high"}


def make_row(name, location="Indiranagar", **kw):
    cost = kw.pop("cost", 450)
    row = {
        "restaurant_id": hashlib.sha1(f"{name}|{location}|{kw}".encode()).hexdigest()[:10],
        "name": name,
        "address": f"{name} street",
        "location": location,
        "areas": kw.pop("areas", [location]),
        "cuisines": kw.pop("cuisines", ["North Indian"]),
        "rating": kw.pop("rating", 4.0),
        "votes": kw.pop("votes", 100),
        "cost_for_two": cost,
        "budget_tier": TIER.get(cost),
        "rest_types": kw.pop("rest_types", ["Casual Dining"]),
        "listing_types": kw.pop("listing_types", ["Dine-out"]),
        "online_order": kw.pop("online_order", False),
        "book_table": kw.pop("book_table", False),
        "top_dishes": [],
        "review_snippets": [],
    }
    assert not kw, kw
    return row


def frame(rows):
    df = pd.DataFrame(rows)
    df["rating"] = df["rating"].astype(float)
    df["cost_for_two"] = df["cost_for_two"].astype("Int64")
    return df


def settings(**kw):
    values = {"min_candidates": 1, "top_k_candidates": 20, "default_top_n": 1, **kw}
    return Settings(_env_file=None, **values)


def retriever(rows, **kw):
    return Retriever(frame(rows), settings(**kw))


def names(result):
    return list(result.candidates["name"])


# ------------------------------------------------------------------ hard filters

BASE = [
    make_row("Pasta Place", cuisines=["Italian", "Pizza"], rating=4.5, cost=900),
    make_row("Dosa Corner", cuisines=["South Indian"], rating=3.6, cost=150),
    make_row("Curry House", cuisines=["North Indian"], rating=4.1, cost=450),
    make_row("New Spot", cuisines=["Italian"], rating=None, cost=450),
    make_row("No Price", cuisines=["Italian"], rating=4.2, cost=None),
    make_row("Elsewhere", location="Koramangala 5th Block", cuisines=["Italian"]),
]


@pytest.fixture
def base():
    return prepare(frame(BASE))


def kept(df, **filters):
    return set(apply_hard_filters(df, AppliedFilters(location="Indiranagar", **filters))["name"])


def test_location_filter(base):
    assert "Elsewhere" not in kept(base)
    assert kept(base) == {"Pasta Place", "Dosa Corner", "Curry House", "New Spot", "No Price"}


def test_budget_filter_excludes_unknown_cost(base):  # E2.11
    assert kept(base, budget_tiers=("medium",)) == {"Curry House", "New Spot"}
    assert kept(base, budget_tiers=("low", "high")) == {"Dosa Corner", "Pasta Place"}


def test_rating_filter_is_inclusive_and_drops_unrated(base):  # E2.13, E2.10
    assert kept(base, min_rating=4.1) == {"Pasta Place", "Curry House", "No Price"}
    assert "New Spot" not in kept(base, min_rating=1.0)
    assert "New Spot" in kept(base, min_rating=0.0)


def test_cuisine_filter_is_any_of_and_exact(base):  # E2.16, E2.15
    assert kept(base, cuisines=("Italian",)) == {"Pasta Place", "New Spot", "No Price"}
    assert kept(base, cuisines=("pizza", "south indian")) == {"Pasta Place", "Dosa Corner"}
    assert kept(base, cuisines=("Indian",)) == set()


def test_empty_cuisine_list_never_matches_a_cuisine_filter():  # E2.12
    df = prepare(frame([make_row("Blank", cuisines=[])]))
    assert kept(df, cuisines=("Italian",)) == set()
    assert kept(df) == {"Blank"}


# ------------------------------------------------------------------ preferences


def test_preferences_validation():
    with pytest.raises(ValidationError):
        UserPreferences(location="Indiranagar", min_rating=5.5)  # E2.03
    with pytest.raises(ValidationError):
        UserPreferences(location="Indiranagar", top_n=11)  # E2.04
    with pytest.raises(ValidationError):
        UserPreferences(location="  ")
    prefs = UserPreferences(
        location=" Indiranagar ",
        cuisines=["Italian", " italian ", "", "Chinese"],  # E2.06
        extras="x" * 600,  # E2.08
        min_rating=3.96,
    )
    assert prefs.location == "Indiranagar"
    assert prefs.cuisines == ["Italian", "Chinese"]
    assert len(prefs.extras) == 500
    assert prefs.min_rating == 4.0


def test_normalise_fixes_case_and_rejects_unknowns():
    r = retriever(BASE)
    prefs = r.normalise(UserPreferences(location="  INDIRANAGAR", cuisines=["italian"]))
    assert (prefs.location, prefs.cuisines) == ("Indiranagar", ["Italian"])  # E2.02
    with pytest.raises(InvalidPreferenceError, match="Bangalore"):  # E2.01
        r.normalise(UserPreferences(location="Delhi"))
    with pytest.raises(InvalidPreferenceError, match="Did you mean Indiranagar"):
        r.normalise(UserPreferences(location="Indranagar"))
    with pytest.raises(InvalidPreferenceError, match="Martian"):  # E2.05
        r.normalise(UserPreferences(location="Indiranagar", cuisines=["Martian"]))


def test_no_budget_and_no_cuisine_is_allowed():  # E2.07
    result = retriever(BASE).retrieve(UserPreferences(location="Indiranagar", min_rating=4.0))
    assert set(names(result)) == {"Pasta Place", "Curry House", "No Price"}
    assert result.relaxations == []


# ------------------------------------------------------------------ relaxation


def italian_spots(n, **kw):
    return [make_row(f"Italian {i}", cuisines=["Italian"], **kw) for i in range(n)]


def test_no_relaxation_when_enough_pass():  # E2.20
    r = retriever(italian_spots(3), min_candidates=3)
    result = r.retrieve(UserPreferences(location="Indiranagar", cuisines=["Italian"]))
    assert result.relaxations == []
    assert result.total_matched == 3


@pytest.mark.parametrize(
    ("budget", "expected_tiers"),
    [
        ("low", ("low", "medium")),
        ("medium", ("low", "medium", "high")),
        ("high", ("medium", "high")),
    ],
)
def test_budget_widening(budget, expected_tiers):  # E2.21-E2.23
    rows = [make_row("A", cost=150), make_row("B", cost=450), make_row("C", cost=900)]
    result = retriever(rows, min_candidates=2).retrieve(
        UserPreferences(location="Indiranagar", budget=budget)
    )
    assert result.filters.budget_tiers == expected_tiers
    assert result.relaxations[0].startswith(f"Widened budget from {budget}")


def test_relaxation_order_and_stops_once_enough():
    rows = [
        make_row("Exact", cuisines=["Italian"], rating=4.5, cost=150),
        make_row("Pricier", cuisines=["Italian"], rating=4.5, cost=450),
        make_row("Lower rated", cuisines=["Italian"], rating=4.0, cost=150),
        make_row("Other cuisine", cuisines=["Chinese"], rating=4.5, cost=150),
    ]
    prefs = UserPreferences(
        location="Indiranagar", cuisines=["Italian"], budget="low", min_rating=4.5
    )

    result = retriever(rows, min_candidates=2).retrieve(prefs)
    assert len(result.relaxations) == 1 and "budget" in result.relaxations[0]
    assert set(names(result)) == {"Exact", "Pricier"}

    result = retriever(rows, min_candidates=3).retrieve(prefs)
    assert [m.split()[0] for m in result.relaxations] == ["Widened", "Lowered"]
    assert result.filters.min_rating == 4.0
    assert set(names(result)) == {"Exact", "Pricier", "Lower rated"}


def test_rating_step_respects_floor():  # E2.25, E2.26
    rows = [make_row("Low", rating=3.0)]
    result = retriever(rows, min_candidates=1).retrieve(
        UserPreferences(location="Indiranagar", min_rating=3.3)
    )
    assert result.relaxations == ["Lowered minimum rating from 3.3 to 3.0"]

    result = retriever([make_row("Low", rating=2.5)], min_candidates=1).retrieve(
        UserPreferences(location="Indiranagar", min_rating=3.0)
    )
    assert not any("rating" in m for m in result.relaxations)


def test_area_widening_uses_home_zone():
    rows = [
        make_row("Here", location="HAL 2nd Stage", areas=["Indiranagar"]),
        make_row("Nearby", location="Indiranagar", areas=["Indiranagar"]),
        make_row("Far", location="Jayanagar", areas=["Jayanagar"]),
    ]
    r = retriever(rows, min_candidates=2)
    assert r.home_zone("HAL 2nd Stage") == "Indiranagar"
    result = r.retrieve(UserPreferences(location="HAL 2nd Stage"))
    assert result.filters.zone == "Indiranagar"
    assert set(names(result)) == {"Here", "Nearby"}
    assert "nearby places" in result.relaxations[0]


def test_area_step_skipped_when_zone_has_no_other_locations():  # E2.27, E2.32
    rows = [make_row("Only", location="Jayanagar"), make_row("Away", location="Indiranagar")]
    result = retriever(rows, min_candidates=2).retrieve(UserPreferences(location="Jayanagar"))
    assert result.relaxations == []
    assert names(result) == ["Only"]


def test_dropped_cuisine_is_still_preferred():
    rows = [
        make_row("Chinese place", cuisines=["Chinese"]),
        make_row("Italian place", cuisines=["Italian"]),
    ]
    result = retriever(rows, min_candidates=2).retrieve(
        UserPreferences(location="Indiranagar", cuisines=["Italian"])
    )
    assert result.filters.cuisine_dropped
    assert result.relaxations[-1].startswith("Dropped the cuisine filter (Italian)")
    assert names(result) == ["Italian place", "Chinese place"]


def test_impossible_filters_return_empty_with_every_step_recorded():  # E2.29
    rows = [
        make_row("Bad", cuisines=["Chinese"], rating=2.0, cost=900),
        make_row("Bad nearby", location="HAL 2nd Stage", areas=["Indiranagar"], rating=2.0),
        make_row("Far Italian", location="Jayanagar", cuisines=["Italian"]),
    ]
    result = retriever(rows, min_candidates=1).retrieve(
        UserPreferences(location="Indiranagar", cuisines=["Italian"], budget="low", min_rating=4.5)
    )
    assert result.is_empty and result.total_matched == 0
    assert [m.split()[0] for m in result.relaxations] == [
        "Widened",
        "Lowered",
        "Widened",
        "Dropped",
    ]
    assert result.restaurants == []


# ------------------------------------------------------------------ scoring and ranking


def test_extras_signal_lifts_an_otherwise_identical_restaurant():
    rows = [
        make_row("Slow", rest_types=["Casual Dining"]),
        make_row("Speedy", rest_types=["Quick Bites"]),
    ]
    result = retriever(rows).retrieve(
        UserPreferences(location="Indiranagar", extras="quick service please")
    )
    assert result.signals == {Signal.QUICK_SERVICE}
    assert names(result) == ["Speedy", "Slow"]


def test_never_more_than_top_k():  # E2.30
    result = retriever(italian_spots(30), top_k_candidates=12).retrieve(
        UserPreferences(location="Indiranagar")
    )
    assert len(result.candidates) == 12
    assert result.total_matched == 30


def test_chain_branches_are_capped():  # E2.54
    rows = [make_row("Chain", location="Indiranagar", votes=1000 + i) for i in range(4)]
    rows += [make_row("Indie", rating=3.5)]
    for i, row in enumerate(rows[:4]):
        row["restaurant_id"] = f"chain{i:05d}"
        row["address"] = f"Branch {i}"
    result = retriever(rows).retrieve(UserPreferences(location="Indiranagar"))
    assert names(result) == ["Chain", "Chain", "Indie"]


def test_ties_are_broken_by_votes_then_name():  # E2.53
    rows = [make_row("Beta"), make_row("Alpha"), make_row("Gamma", votes=101)]
    result = retriever(rows).retrieve(UserPreferences(location="Indiranagar"))
    assert names(result) == ["Gamma", "Alpha", "Beta"]


def test_unrated_included_only_without_minimum_and_ranked_last():  # E2.10
    rows = [make_row("Fresh", rating=None, votes=0), make_row("Rated", rating=3.1)]
    r = retriever(rows)
    assert names(r.retrieve(UserPreferences(location="Indiranagar"))) == ["Rated", "Fresh"]
    assert names(r.retrieve(UserPreferences(location="Indiranagar", min_rating=3.0))) == ["Rated"]


def test_pre_score_handles_zero_ranges():  # E2.50, E2.51, E2.52
    df = prepare(frame([make_row("A", votes=0), make_row("B", votes=0)]))
    scores = pre_score(df, set())
    assert scores.notna().all()
    assert list(scores) == [pytest.approx(0.8), pytest.approx(0.8)]
    single = prepare(frame([make_row("Solo")]))
    assert list(pre_score(single, {Signal.DELIVERY})) == [pytest.approx(0.8)]
    assert pre_score(single.iloc[0:0], set()).empty


def test_candidates_convert_to_restaurants():
    result = retriever(BASE).retrieve(UserPreferences(location="Indiranagar"))
    restaurants = result.restaurants
    assert len(restaurants) == len(result.candidates) == 5
    assert {r.name for r in restaurants if r.rating is None} == {"New Spot"}
    assert not any(column.startswith("_") for column in result.candidates.columns)
    assert result.elapsed_ms >= 0
