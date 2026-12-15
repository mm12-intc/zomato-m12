"""Response cache and per-request logging (Phase 6, edge cases E6.01-E6.12)."""

import json
import logging

import pytest

from factories import make_row, retriever, settings
from restaurant_recs.cache import ResponseCache, cache_key
from restaurant_recs.llm import LLMUnavailable
from restaurant_recs.models import Recommendation, RecommendationResult, UserPreferences
from restaurant_recs.recommender import Recommender
from restaurant_recs.repository import to_restaurant
from test_recommender import PREFS, ROWS, FakeRanker, names, pick


class Clock:
    def __init__(self):
        self.now = 0.0

    def __call__(self):
        return self.now


def result(fallback_reason=None, empty=False):
    restaurant = to_restaurant(ROWS[0])
    recommendations = (
        []
        if empty
        else [Recommendation(rank=1, restaurant=restaurant, explanation="Good.", source="llm")]
    )
    return RecommendationResult(
        recommendations=recommendations,
        summary=None,
        relaxations=[],
        candidate_count=5,
        model=None,
        prompt_version="system_v2",
        fallback_reason=fallback_reason,
        latency_ms=1,
    )


def make_recommender(ranker, cache=None, data_version="build-1", rows=ROWS, **kw):
    return Recommender(
        retriever(rows), ranker, settings(**kw), cache=cache, data_version=data_version
    )


# ---------------------------------------------------------------------- the key


def key(prefs=PREFS, data_version="build-1", **kw):
    return cache_key(prefs, settings(**kw), data_version)


def test_key_ignores_order_case_and_spacing():  # E6.01
    a = UserPreferences(
        location="Indiranagar",
        cuisines=["Italian", "Chinese"],
        extras="Quick  service, family friendly",
    )
    b = UserPreferences(
        location="  indiranagar ",
        cuisines=["chinese", "ITALIAN"],
        extras="quick service,   FAMILY friendly",
    )
    assert key(a) == key(b)


@pytest.mark.parametrize(
    "change",
    [
        {"prompt_version": "system_v1"},
        {"llm_model": "openai/gpt-oss-120b"},
        {"llm_reasoning_effort": "low"},
    ],
)
def test_key_changes_with_prompt_model_and_effort(change):  # E6.02
    assert key(**change) != key()


def test_key_changes_with_data_build_and_preferences():  # E6.02
    assert key(data_version="build-2") != key()
    assert key(PREFS.model_copy(update={"top_n": 4})) != key()
    assert key(PREFS.model_copy(update={"min_rating": 4.0})) != key()


# ---------------------------------------------------------------------- the store


def test_entry_expires_after_ttl():  # E6.05
    clock = Clock()
    cache = ResponseCache(ttl_seconds=600, max_entries=10, clock=clock)
    cache.put("k", result())
    clock.now = 599
    assert cache.get("k") is not None
    clock.now = 600
    assert cache.get("k") is None and len(cache) == 0


def test_least_recently_used_entry_is_dropped():  # E6.04
    cache = ResponseCache(ttl_seconds=600, max_entries=2)
    cache.put("a", result())
    cache.put("b", result())
    cache.get("a")  # "a" is now the most recent
    cache.put("c", result())
    assert cache.get("b") is None
    assert cache.get("a") is not None and cache.get("c") is not None


@pytest.mark.parametrize("bad", [result(fallback_reason="connection"), result(empty=True)])
def test_fallback_and_empty_results_are_not_stored(bad):  # E6.03
    cache = ResponseCache(ttl_seconds=600, max_entries=10)
    cache.put("k", bad)
    assert cache.get("k") is None


@pytest.mark.parametrize(("ttl", "size"), [(0, 10), (600, 0)])
def test_cache_can_be_switched_off(ttl, size):
    s = settings(cache_ttl_seconds=ttl, cache_max_entries=size)
    assert ResponseCache.from_settings(s) is None


# ---------------------------------------------------------------------- in the recommender


def test_repeat_question_is_answered_from_the_cache():
    ranker = FakeRanker([pick("C"), pick("A"), pick("B")])
    recommender = make_recommender(ranker)
    first = recommender.recommend(PREFS)
    again = recommender.recommend(PREFS.model_copy(update={"location": " indiranagar"}))
    assert len(ranker.messages) == 1  # the LLM was called once
    assert not first.cached and again.cached
    assert names(again) == names(first) == ["C", "A", "B"]


def test_fallback_is_not_reused_once_the_llm_recovers():  # E6.03
    ranker = FakeRanker(error=LLMUnavailable("connection", "down"))
    recommender = make_recommender(ranker)
    assert recommender.recommend(PREFS).used_fallback
    ranker.error, ranker.picks = None, [pick("B")]
    recovered = recommender.recommend(PREFS)
    assert not recovered.used_fallback and not recovered.cached
    assert len(ranker.messages) == 2


def test_new_prompt_version_misses_the_cache():  # E6.02
    cache = ResponseCache(ttl_seconds=600, max_entries=10)
    ranker = FakeRanker([pick("A")])
    make_recommender(ranker, cache=cache).recommend(PREFS)
    make_recommender(ranker, cache=cache, prompt_version="system_v1").recommend(PREFS)
    assert len(ranker.messages) == 2


def test_no_cache_when_switched_off():
    ranker = FakeRanker([pick("A")])
    recommender = make_recommender(ranker, cache_ttl_seconds=0)
    recommender.recommend(PREFS)
    recommender.recommend(PREFS)
    assert recommender.cache is None and len(ranker.messages) == 2


# ---------------------------------------------------------------------- logging


def logged(caplog):
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("recommendation ")]
    return [json.loads(line.removeprefix("recommendation ")) for line in lines]


def test_one_json_log_line_per_request_without_the_extras_text(caplog):  # E6.10
    caplog.set_level(logging.INFO, logger="restaurant_recs.recommender")
    prefs = PREFS.model_copy(update={"extras": "quick service for my wife Priya, call 98450 12345"})
    recommender = make_recommender(FakeRanker([pick("A"), pick("B")]))
    recommender.recommend(prefs)
    recommender.recommend(prefs)

    first, second = logged(caplog)
    assert first["extras_chars"] == len(prefs.extras)
    assert first["extras_signals"] == ["quick service"]
    assert first["prompt_version"] == "system_v2" and first["effort"] == "medium"
    assert first["tokens_in"] == 10 and first["llm_picks"] == 2 and not first["cached"]
    assert second["cached"] is True
    text = " ".join(r.getMessage() for r in caplog.records)
    assert "Priya" not in text and "98450" not in text


def test_fallback_log_has_nulls_not_errors(caplog):  # E6.12
    caplog.set_level(logging.INFO, logger="restaurant_recs.recommender")
    make_recommender(FakeRanker(error=LLMUnavailable("rate_limit", "slow down"))).recommend(PREFS)
    (record,) = logged(caplog)
    assert record["fallback_reason"] == "rate_limit"
    assert record["model"] is None and record["tokens_in"] is None


def test_empty_result_is_logged_and_not_cached(caplog):
    caplog.set_level(logging.INFO, logger="restaurant_recs.recommender")
    rows = [*ROWS, make_row("Low", location="Jayanagar", rating=3.0)]
    recommender = make_recommender(FakeRanker(), rows=rows)
    prefs = UserPreferences(location="Jayanagar", min_rating=4.0)
    assert recommender.recommend(prefs).is_empty
    assert len(recommender.cache) == 0
    (record,) = logged(caplog)
    assert record["picks"] == 0 and record["model"] is None


def test_no_secret_in_the_log(caplog):  # E6.11
    caplog.set_level(logging.INFO, logger="restaurant_recs.recommender")
    make_recommender(FakeRanker([pick("A")]), groq_api_key="gsk_test_secret").recommend(PREFS)
    assert "gsk_test_secret" not in " ".join(r.getMessage() for r in caplog.records)
