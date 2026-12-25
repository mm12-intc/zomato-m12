"""Recommender tests with a stand-in ranker: no network."""

import pytest

from factories import make_row, retriever, settings
from restaurant_recs.llm import LLMResponse, LLMUnavailable
from restaurant_recs.models import LLMRecommendation, LLMUsage, RankedPick, UserPreferences
from restaurant_recs.prompting import PromptNotFoundError
from restaurant_recs.recommender import (
    Recommender,
    describe,
    is_about_another,
    named_restaurants,
    validate_picks,
)
from restaurant_recs.repository import to_restaurant

# Five Indiranagar places with clear pre-score order: A best ... E worst.
ROWS = [
    make_row(name, cuisines=["Italian"], rating=rating, votes=votes, online_order=True)
    for name, rating, votes in [
        ("A", 4.8, 900),
        ("B", 4.6, 700),
        ("C", 4.4, 500),
        ("D", 4.2, 300),
        ("E", 4.0, 100),
    ]
]
ID = {row["name"]: row["restaurant_id"] for row in ROWS}
PREFS = UserPreferences(location="Indiranagar", cuisines=["Italian"], top_n=3)


def pick(name_or_id, explanation="Fits well.", caveats=None):
    return RankedPick(
        restaurant_id=ID.get(name_or_id, name_or_id), explanation=explanation, caveats=caveats
    )


class FakeRanker:
    def __init__(self, picks=(), summary="Good choices.", error=None):
        self.picks, self.summary, self.error = list(picks), summary, error
        self.messages = []

    def rank(self, system_prompt, message):
        self.messages.append(message)
        if self.error:
            raise self.error
        return LLMResponse(
            recommendation=LLMRecommendation(picks=self.picks, summary=self.summary),
            model="openai/gpt-oss-120b",
            usage=LLMUsage(prompt_tokens=10, completion_tokens=5),
            latency_ms=5,
            request_id="chatcmpl-1",
        )


def run(ranker, prefs=PREFS, rows=ROWS):
    recommender = Recommender(retriever(rows), ranker, settings())
    return recommender.recommend(prefs)


def names(result):
    return [r.restaurant.name for r in result.recommendations]


def sources(result):
    return [r.source for r in result.recommendations]


def test_llm_order_is_kept_and_facts_come_from_the_data():
    result = run(FakeRanker([pick("C", "Lovely."), pick("A"), pick("E", caveats=" Busy. ")]))
    assert names(result) == ["C", "A", "E"]
    assert [r.rank for r in result.recommendations] == [1, 2, 3]
    assert sources(result) == ["llm"] * 3
    first = result.recommendations[0]
    assert first.explanation == "Lovely."
    assert first.restaurant.rating == 4.4 and first.restaurant.votes == 500
    assert result.recommendations[2].caveats == "Busy."
    assert result.summary == "Good choices."
    assert result.model == "openai/gpt-oss-120b"
    assert not result.used_fallback
    assert result.candidate_count == 5 and result.candidates_sent == 5


def test_unknown_id_is_dropped_and_list_topped_up():  # E3.10, E3.15
    result = run(FakeRanker([pick("C"), pick("zzzzzzzzzz"), pick("A")]))
    assert result.dropped_ids == ["zzzzzzzzzz"]
    assert names(result) == ["C", "A", "B"]  # B is the best remaining pre-score
    assert sources(result) == ["llm", "llm", "fallback"]
    assert result.recommendations[2].explanation == describe(result.recommendations[2].restaurant)


def test_duplicates_and_case_are_handled():  # E3.11, E3.12
    result = run(FakeRanker([pick("B"), pick(f"  {ID['B'].upper()} "), pick("D"), pick("A")]))
    assert names(result) == ["B", "D", "A"]
    assert result.dropped_ids == []


def test_extra_picks_are_cut_to_top_n():  # E3.14
    result = run(FakeRanker([pick(n) for n in "EDCBA"]))
    assert names(result) == ["E", "D", "C"]


@pytest.mark.parametrize("picks", [[], [pick("nope-1"), pick("nope-2")]])
def test_no_usable_picks_falls_back(picks):  # E3.16
    result = run(FakeRanker(picks))
    assert result.fallback_reason == "invalid_output"
    assert names(result) == ["A", "B", "C"]
    assert sources(result) == ["fallback"] * 3
    assert result.summary is None and result.model is None


@pytest.mark.parametrize("reason", ["connection", "rate_limit", "config", "truncated"])
def test_llm_failure_gives_templated_fallback(reason):  # E3.22-E3.25
    result = run(FakeRanker(error=LLMUnavailable(reason, "down")))
    assert result.fallback_reason == reason
    assert names(result) == ["A", "B", "C"]
    assert result.recommendations[0].explanation.startswith("Rated 4.8 from 900 votes")


def test_blank_explanation_and_summary():  # E3.17, E3.19
    result = run(FakeRanker([pick("A", "   "), pick("B"), pick("C")], summary="  "))
    assert result.recommendations[0].explanation == describe(result.recommendations[0].restaurant)
    assert result.summary is None


def test_no_candidates_never_calls_the_llm():  # E2.29
    ranker = FakeRanker([pick("A")])
    rows = [*ROWS, make_row("Low", location="Jayanagar", rating=3.0)]
    result = run(ranker, UserPreferences(location="Jayanagar", min_rating=4.0), rows=rows)
    assert result.is_empty
    assert ranker.messages == []
    assert result.relaxations  # what was tried is still reported


def test_fewer_candidates_than_top_n():  # E3.06, E2.32
    ranker = FakeRanker([pick("A"), pick("B")])
    result = run(ranker, PREFS.model_copy(update={"top_n": 5}), rows=ROWS[:2])
    assert ranker.messages[0].top_n == 2
    assert names(result) == ["A", "B"]


def test_relaxations_reach_the_prompt():
    rows = [make_row("Cheap", cost=150), make_row("Pricey", cost=900)]
    ranker = FakeRanker([pick(rows[1]["restaurant_id"])])
    prefs = UserPreferences(location="Indiranagar", budget="high", top_n=2)
    recommender = Recommender(retriever(rows, min_candidates=2), ranker, settings())
    result = recommender.recommend(prefs)
    assert result.relaxations == ["Widened budget from high to medium or high"]
    assert "Widened budget from high" in ranker.messages[0].text


def test_missing_prompt_fails_at_start_up():  # E3.07
    with pytest.raises(PromptNotFoundError):
        Recommender(retriever(ROWS), FakeRanker(), settings(prompt_version="missing"))


def test_validate_picks_directly():
    kept, dropped = validate_picks(
        [pick("A"), pick("x"), pick("A"), pick("B")], [ID["A"], ID["B"]], top_n=1
    )
    assert [i for i, _ in kept] == [ID["A"]]
    assert dropped == ["x"]


@pytest.mark.parametrize(
    ("row", "expected"),
    [
        (
            make_row(
                "X",
                cuisines=["Italian", "Pizza"],
                rating=4.3,
                votes=1520,
                cost=900,
                online_order=True,
                book_table=True,
            ),
            "Rated 4.3 from 1,520 votes, ₹900 for two, serves Italian and Pizza. "
            "Takes online orders and table bookings.",
        ),
        (
            make_row("Y", cuisines=["A", "B", "C", "D"], rating=None, cost=None),
            "New on Zomato, not rated yet, serves A, B and C.",
        ),
    ],
)
def test_describe(row, expected):
    assert describe(to_restaurant(row)) == expected


# ---------------------------------------------------------------------- mismatched text

# The live case (Indiranagar, Italian): Onesta's id came back with Django's explanation.
NAMED = [
    make_row(name, cuisines=["Italian"], rating=rating, votes=500)
    for name, rating in [
        ("Toit", 4.7),
        ("Onesta", 4.6),
        ("Chianti", 4.5),
        ("Django", 4.4),
        ("The Pizza Bakery", 4.3),
    ]
]
NAMED_ID = {row["name"]: row["restaurant_id"] for row in NAMED}
CANDIDATE_NAMES = [row["name"] for row in NAMED]


def named_pick(name, explanation, caveats=None):
    return RankedPick(restaurant_id=NAMED_ID[name], explanation=explanation, caveats=caveats)


def test_pick_whose_text_is_about_another_restaurant_is_dropped():
    ranker = FakeRanker(
        [
            named_pick("Onesta", "Django offers quick Italian bites at ₹800 for two."),
            named_pick("Toit", "Toit is rated 4.7 and busy at weekends."),
            named_pick("Chianti", "Chianti serves classic pasta."),
        ],
        summary="Django is quickest, then Toit and Chianti.",
    )
    result = run(ranker, rows=NAMED)
    assert result.mismatched_ids == [NAMED_ID["Onesta"]]
    # Onesta comes back only as the top-up, with text built from its own data.
    assert names(result) == ["Toit", "Chianti", "Onesta"]
    assert sources(result) == ["llm", "llm", "fallback"]
    assert "Django" not in result.recommendations[2].explanation
    assert result.summary is None  # it praised Django, which isn't shown
    assert not result.used_fallback


def test_text_naming_its_own_restaurant_is_kept():
    ranker = FakeRanker(
        [
            named_pick("Toit", "Unlike Chianti, Toit takes big groups."),  # comparison
            named_pick("Chianti", "Rated 4.5 for its pasta."),  # names nobody
            named_pick("Onesta", "Good pizza.", caveats="Onesta is often full."),
        ],
        summary="Toit, Chianti and Onesta all fit.",
    )
    result = run(ranker, rows=NAMED)
    assert names(result) == ["Toit", "Chianti", "Onesta"]
    assert sources(result) == ["llm"] * 3
    assert result.mismatched_ids == []
    assert result.summary == "Toit, Chianti and Onesta all fit."


def test_all_picks_about_other_restaurants_falls_back():
    ranker = FakeRanker(
        [named_pick("Onesta", "Django is quick."), named_pick("Toit", "Chianti is calm.")]
    )
    result = run(ranker, rows=NAMED)
    assert result.fallback_reason == "invalid_output"
    assert sources(result) == ["fallback"] * 3


@pytest.mark.parametrize(
    ("text", "own", "about_another"),
    [
        ("Django offers quick bites.", "Onesta", True),
        ("Onesta beats Django on price.", "Onesta", False),
        ("Rated 4.6 with good pizza.", "Onesta", False),  # names no candidate
        ("a quiet cafe for work", "Onesta", False),  # case-sensitive: not "Cafe"
        ("Toit Brewpub has craft beer.", "Toit", True),  # longer name wins
        ("Toit has craft beer.", "Toit Brewpub", True),  # names the other candidate, Toit
        ("Domino\u2019s  delivers fast.", "Domino's", False),  # curly quote, spacing
        ("The Pizza Bakery is cosy.", "Chianti", True),
    ],
)
def test_is_about_another(text, own, about_another):
    names = [*CANDIDATE_NAMES, "Cafe", "Toit Brewpub", "Domino's"]
    assert is_about_another(text, own, names) is about_another


def test_named_restaurants():
    found = named_restaurants(
        "Toit Brewpub and Chianti, not Toitville.", ["Toit", "Toit Brewpub", "Chianti"]
    )
    assert found == {"Toit Brewpub", "Chianti"}
