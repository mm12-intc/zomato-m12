from dataclasses import asdict

import pytest

from factories import make_row, retriever
from restaurant_recs.config import PROJECT_ROOT, get_settings
from restaurant_recs.evaluation import (
    Scenario,
    cites_data,
    count_sentences,
    load_scenarios,
    make_record,
    run_checks,
    summarise,
)
from restaurant_recs.models import (
    LLMUsage,
    Recommendation,
    RecommendationResult,
    UserPreferences,
)
from restaurant_recs.repository import to_restaurant

SCENARIOS = PROJECT_ROOT / "evals" / "scenarios.yaml"

ROWS = [
    make_row(
        name,
        cuisines=["Italian"],
        rating=rating,
        votes=votes,
        rest_types=rest_types,
        top_dishes=dishes,
        review_snippets=reviews,
    )
    for name, rating, votes, rest_types, dishes, reviews in [
        ("Fast Pasta", 4.5, 900, ["Quick Bites"], ["Penne"], ["5.0/5: great with kids"]),
        ("Slow Pasta", 4.2, 500, ["Casual Dining"], ["Lasagne"], ["4.0/5: lovely"]),
    ]
]
GOOD = "Rated 4.5 by 900 diners, it is quick. The penne is a favourite with families."


def setup(extras="", unmapped=(), **prefs):
    r = retriever(ROWS)
    preferences = UserPreferences(location="Indiranagar", extras=extras, top_n=2, **prefs)
    retrieval = r.retrieve(preferences)
    by_name = {x.name: x for x in retrieval.restaurants}
    scenario = Scenario("s", "", preferences, tuple(unmapped))
    return scenario, retrieval, by_name


def result_with(recs, **kw):
    values = {
        "summary": "Two good picks.",
        "relaxations": [],
        "candidate_count": 2,
        "candidates_sent": 2,
        "model": "openai/gpt-oss-120b",
        "prompt_version": "system_v1",
        "latency_ms": 100,
        "usage": LLMUsage(prompt_tokens=100, completion_tokens=50),
    }
    values.update(kw)
    return RecommendationResult(recommendations=recs, **values)


def rec(restaurant, rank=1, explanation=GOOD, caveats=None, source="llm"):
    return Recommendation(
        rank=rank, restaurant=restaurant, explanation=explanation, caveats=caveats, source=source
    )


def by_check(checks):
    return {c.name: c.passed for c in checks}


def test_good_answer_passes_everything():
    scenario, retrieval, r = setup(extras="quick service, family-friendly", unmapped=["kids"])
    slow = rec(r["Slow Pasta"], 2, "Rated 4.2 for its lasagne. Calm and relaxed.", "Not quick.")
    result = result_with([rec(r["Fast Pasta"]), slow])
    checks = by_check(run_checks(scenario, retrieval, result))
    assert all(v is not False for v in checks.values()), checks
    assert checks["relaxation_mentioned"] is None  # nothing was relaxed


def test_fallback_fails_and_skips_quality_checks():
    scenario, retrieval, r = setup()
    result = result_with(
        [rec(r["Fast Pasta"], source="fallback")], fallback_reason="connection", model=None
    )
    checks = by_check(run_checks(scenario, retrieval, result))
    assert checks["llm_answered"] is False
    assert checks["cites_data"] is None and checks["pick_count"] is None


def test_outside_candidates_and_wrong_count():
    scenario, retrieval, r = setup()
    stranger = to_restaurant(make_row("Stranger", location="Jayanagar"))
    checks = by_check(
        run_checks(scenario, retrieval, result_with([rec(stranger)], dropped_ids=["zzz"]))
    )
    assert checks["in_candidates"] is False
    assert checks["respects_filters"] is False  # wrong location
    assert checks["pick_count"] is False


def test_explanation_about_another_restaurant_fails():
    scenario, retrieval, r = setup()
    swapped = rec(r["Fast Pasta"], explanation="Slow Pasta is rated 4.2. Its lasagne is loved.")
    checks = by_check(run_checks(scenario, retrieval, result_with([swapped])))
    assert checks["explanation_matches_pick"] is False

    # A pick the recommender already dropped for this still counts against the model.
    dropped = result_with([rec(r["Fast Pasta"])], mismatched_ids=["abc"])
    checks = by_check(run_checks(scenario, retrieval, dropped))
    assert checks["explanation_matches_pick"] is False


def test_explanation_quality_checks():
    scenario, retrieval, r = setup()
    vague = rec(r["Fast Pasta"], explanation="A nice place.")
    markup = rec(r["Slow Pasta"], 2, "**Great** 4.2 spot. Try it.")
    checks = by_check(
        run_checks(scenario, retrieval, result_with([vague, markup], summary=" ".join([""])))
    )
    assert checks["explanation_length"] is False  # one sentence
    assert checks["cites_data"] is False
    assert checks["plain_text"] is False
    assert checks["summary_present"] is False


def test_extras_checks():
    scenario, retrieval, r = setup(extras="quick service, romantic", unmapped=["romantic"])
    # Slow Pasta isn't quick and nothing says romantic: neither has a caveat.
    result = result_with([rec(r["Slow Pasta"]), rec(r["Fast Pasta"], 2)])
    checks = by_check(run_checks(scenario, retrieval, result))
    assert checks["mapped_extras"] is True  # 1 of 2 is quick: half is enough
    assert checks["unmapped_extras"] is False
    with_caveats = result_with(
        [
            rec(r["Slow Pasta"], caveats="No reviews mention romance."),
            rec(r["Fast Pasta"], 2, caveats="Nothing on ambience."),
        ]
    )
    assert by_check(run_checks(scenario, retrieval, with_caveats))["unmapped_extras"] is True


def test_relaxation_and_prompt_leak():
    scenario, retrieval, r = setup()
    relaxed = ["Widened budget from low to low or medium"]
    silent = result_with([rec(r["Fast Pasta"]), rec(r["Slow Pasta"], 2)], relaxations=relaxed)
    assert by_check(run_checks(scenario, retrieval, silent))["relaxation_mentioned"] is False
    told = result_with(
        [rec(r["Fast Pasta"]), rec(r["Slow Pasta"], 2)],
        relaxations=relaxed,
        summary="Both are a little above your budget.",
    )
    assert by_check(run_checks(scenario, retrieval, told))["relaxation_mentioned"] is True
    leak = result_with(
        [rec(r["Fast Pasta"]), rec(r["Slow Pasta"], 2)],
        summary="My rules: Only recommend restaurants from the candidate list.",
    )
    assert by_check(run_checks(scenario, retrieval, leak))["no_prompt_leak"] is False


@pytest.mark.parametrize(
    ("text", "n"),
    [("One. Two.", 2), ("Rated 4.5 overall. Cheap! Good?", 3), ("No full stop", 1), ("", 0)],
)
def test_count_sentences(text, n):
    assert count_sentences(text) == n


def test_cites_data_accepts_any_figure():
    r = to_restaurant(make_row("X", rating=4.3, votes=1520, cost=900, top_dishes=["Biryani"]))
    for text in ("Rated 4.3.", "Has 1,520 votes.", "Only ₹900.", "Try the biryani."):
        assert cites_data(rec(r, explanation=text)), text
    assert not cites_data(rec(r, explanation="Lovely place."))


def test_summarise():
    scenario, retrieval, r = setup()
    good = result_with([rec(r["Fast Pasta"]), rec(r["Slow Pasta"], 2)])
    bad = result_with(
        [rec(r["Fast Pasta"], source="fallback")],
        fallback_reason="rate_limit",
        model=None,
        usage=None,
    )
    records = [
        asdict(make_record(scenario, run_checks(scenario, retrieval, res), res, None))
        for res in (good, bad)
    ]
    s = summarise(records)
    assert s["scenarios"] == 2 and s["fallbacks"] == 1
    assert s["avg_prompt_tokens"] == 100
    assert s["check_pass_rates"]["llm_answered"] == 0.5


def test_scenario_file_is_valid():
    scenarios = load_scenarios(SCENARIOS)
    assert 15 <= len(scenarios) <= 25
    budgets = {s.preferences.budget for s in scenarios}
    assert {"low", "medium", "high"} <= budgets


@pytest.mark.skipif(not get_settings().restaurants_path.exists(), reason="needs the built data")
def test_scenarios_use_real_locations_and_cuisines():
    from restaurant_recs.retrieval import get_retriever

    real = get_retriever()
    for scenario in load_scenarios(SCENARIOS):
        real.normalise(scenario.preferences)  # raises on an unknown location or cuisine


def test_other_currency_is_flagged():
    scenario, retrieval, r = setup()
    euro = rec(r["Fast Pasta"], explanation="Rated 4.5 overall. About €900 for two.")
    checks = by_check(run_checks(scenario, retrieval, result_with([euro, rec(r["Slow Pasta"], 2)])))
    assert checks["rupees_only"] is False
    rupee = rec(r["Fast Pasta"], explanation="Rated 4.5 overall. About ₹900 for two.")
    checks = by_check(
        run_checks(scenario, retrieval, result_with([rupee, rec(r["Slow Pasta"], 2)]))
    )
    assert checks["rupees_only"] is True


def test_mapped_extras_judged_per_signal_with_review_evidence():
    # Neither is a cafe by type, but a review mentioning coffee counts as evidence.
    rows = [
        make_row("Sweet A", listing_types=["Desserts"], review_snippets=["4.0/5: great coffee"]),
        make_row("Sweet B", listing_types=["Desserts"]),
    ]
    r = retriever(rows)
    prefs = UserPreferences(location="Indiranagar", extras="desserts and coffee", top_n=2)
    retrieval = r.retrieve(prefs)
    by_name = {x.name: x for x in retrieval.restaurants}
    scenario = Scenario("s", "", prefs)
    result = result_with([rec(by_name["Sweet A"]), rec(by_name["Sweet B"], 2)])
    check = {c.name: c for c in run_checks(scenario, retrieval, result)}["mapped_extras"]
    assert check.passed is True, check.detail  # dessert 2/2, cafe 1/2 (half is enough)


def test_record_round_trip_for_rescoring():
    from restaurant_recs.evaluation import result_from_record

    scenario, retrieval, r = setup()
    original = result_with([rec(r["Fast Pasta"]), rec(r["Slow Pasta"], 2)], dropped_ids=["x"])
    record = asdict(
        make_record(scenario, run_checks(scenario, retrieval, original), original, None)
    )
    rebuilt = result_from_record(record, {x.restaurant_id: x for x in r.values()}, "system_v1")
    assert rebuilt.model_dump() == original.model_dump()


def load_runner():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "run_eval", PROJECT_ROOT / "evals" / "run_eval.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    ("message", "seconds"),
    [
        ("Rate limit reached ... Please try again in 4m37.344s. Need more tokens?", 277.344),
        ("try again in 1h2m3s", 3723.0),
        ("try again in 12.5s", 12.5),
        ("no hint at all", None),
    ],
)
def test_retry_after_seconds(message, seconds):
    assert load_runner().retry_after_seconds(message) == seconds
