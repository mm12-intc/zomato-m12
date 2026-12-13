"""Unit tests for the cleaning functions. IDs refer to Documents/edge-case.md."""

import math

import pytest

from restaurant_recs.ingestion import cleaning as c


def mangle(text: str, layers: int) -> str:
    """Reproduce the dataset's damage: UTF-8 bytes wrongly decoded as Latin-1, repeatedly."""
    for _ in range(layers):
        text = text.encode("utf-8").decode("latin-1")
    return text


# ----------------------------------------------------------------- rating (E1.10-E1.17)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("4.1/5", 4.1),
        ("4.1 /5", 4.1),
        (" 4.1/5 ", 4.1),
        ("5/5", 5.0),
        ("5.0/5", 5.0),
        ("4.1", 4.1),
        ("NEW", None),
        ("new", None),
        ("-", None),
        ("", None),
        (None, None),
        (math.nan, None),
        ("6.2/5", None),
        ("0/5", None),
        ("Rated 4", None),
    ],
)
def test_parse_rating(raw, expected):
    assert c.parse_rating(raw) == expected


# ------------------------------------------------------------------- cost (E1.20-E1.24)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("1,200", 1200),
        ("300", 300),
        ("300.0", 300),
        ("₹300", 300),
        ("Rs. 300", 300),
        ("Rs 1,500", 1500),
        ("", None),
        (None, None),
        (math.nan, None),
        ("0", None),
        ("-200", None),
        (-200, None),
        ("free", None),
    ],
)
def test_parse_cost(raw, expected):
    assert c.parse_cost(raw) == expected


# ------------------------------------------------------------- lists (E1.30-E1.33)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("North Indian, Chinese", ["North Indian", "Chinese"]),
        ("Chinese, , Thai,", ["Chinese", "Thai"]),
        ("Chinese, chinese, CHINESE", ["Chinese"]),
        ("  Fast   Food ,Pizza", ["Fast Food", "Pizza"]),
        ("BBQ, McDonald's", ["BBQ", "McDonald's"]),  # no title-casing (E1.33)
        (None, []),
        ("", []),
        (math.nan, []),
    ],
)
def test_split_list(raw, expected):
    assert c.split_list(raw) == expected


def test_normalise_cuisines_applies_alias_and_dedups():
    assert c.normalise_cuisines(["Afghani", "Afghan", "Kebab"]) == ["Afghan", "Kebab"]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("Yes", True), ("yes", True), (" YES ", True), ("No", False), ("", False), (None, False)],
)
def test_parse_yes_no(raw, expected):
    assert c.parse_yes_no(raw) is expected


# --------------------------------------------------------------- encoding (E1.36)


@pytest.mark.parametrize("layers", [1, 2, 4])
def test_fix_mojibake_repairs_repeated_damage(layers):
    assert c.fix_mojibake(mangle("Café Down The Alley", layers)) == "Café Down The Alley"


def test_fix_mojibake_repairs_emoji():
    assert c.fix_mojibake(mangle("Loved it 😊", 1)) == "Loved it 😊"


def test_fix_mojibake_maps_stray_cp1252_apostrophe():
    assert c.fix_mojibake("Brother\x92s Bar") == "Brother’s Bar"


def test_fix_mojibake_drops_or_salvages_undecodable_runs():
    # Seen in reviews: damage that no longer decodes; the last char is the cp1252 byte.
    assert c.fix_mojibake("itÃ\x83\x83Ã\x82\x83Ã\x82\x92s good") == "it’s good"


@pytest.mark.parametrize(
    "text",
    ["Café", "Crème brûlée", "Piñata", "100°C", "Plain ASCII", "Kannada ಬೆಂಗಳೂರು", "“quoted”"],
)
def test_fix_mojibake_leaves_correct_text_alone(text):
    assert c.fix_mojibake(text) == text


def test_clean_text():
    assert c.clean_text("  Spice \n Garden  ") == "Spice Garden"
    assert c.clean_text("   ") is None
    assert c.clean_text(None) is None
    assert c.clean_text(mangle("Café", 2)) == "Café"


# --------------------------------------------------------------- reviews (E1.40-E1.47)

REVIEWS = (
    "[('Rated 4.0', 'RATED\\n  Great food and   friendly staff.'), "
    "('Rated 3.0', 'RATED\\n  Slow service.'), "
    "('Rated 5.0', 'RATED\\n  Loved it!'), "
    "('Rated 4.0', 'RATED\\n  Fourth one.')]"
)


def test_parse_reviews_keeps_three_with_ratings():
    assert c.parse_reviews(REVIEWS) == [
        "4.0/5: Great food and friendly staff.",
        "3.0/5: Slow service.",
        "5.0/5: Loved it!",
    ]


@pytest.mark.parametrize(
    "raw",
    ["[]", "", None, "[('Rated 4.0', 'RATED\\n  never closed", "not a list", "{'a': 1}"],
)
def test_parse_reviews_bad_input_returns_empty(raw):
    assert c.parse_reviews(raw) == []


def test_parse_reviews_skips_oversized_input(monkeypatch):
    monkeypatch.setattr(c, "MAX_REVIEWS_INPUT_CHARS", 10)
    assert c.parse_reviews(REVIEWS) == []


def test_parse_reviews_truncates_long_text():
    long_body = "word " * 200
    snippets = c.parse_reviews(f"[('Rated 4.0', 'RATED\\n  {long_body}')]", max_chars=300)
    assert len(snippets[0]) <= 300
    assert snippets[0].endswith("…")


def test_parse_reviews_without_rating_and_empty_bodies():
    raw = "[(None, 'RATED\\n  No rating here'), ('Rated 4.0', 'RATED\\n   '), ('x',)]"
    assert c.parse_reviews(raw) == ["No rating here"]


def test_truncate():
    assert c.truncate("short", 10) == "short"
    result = c.truncate("alpha beta gamma delta", 12)
    assert len(result) <= 12
    assert result == "alpha beta…"


# ---------------------------------------------------------------- budget tier (E1.26)


@pytest.mark.parametrize(
    ("cost", "expected"),
    [(None, None), (1, "low"), (300, "low"), (301, "medium"), (600, "medium"), (601, "high")],
)
def test_budget_tier_boundaries(cost, expected):
    assert c.budget_tier(cost, low_max=300, medium_max=600) == expected


# ---------------------------------------------------------- dedup key and IDs (E1.53)


def test_dedup_key_normalises_case_space_and_punctuation():
    a = c.dedup_key("Spice Garden", "12, Main Road, Banashankari", "Banashankari")
    b = c.dedup_key("spice garden ", "12, MAIN ROAD,  Banashankari.", "Banashankari")
    assert a == b


def test_dedup_key_falls_back_to_location_without_address():
    assert c.dedup_key("Chai Stop", None, "BTM") == c.dedup_key("Chai Stop", "  ", "btm")
    assert c.dedup_key("Chai Stop", None, "BTM") != c.dedup_key("Chai Stop", None, "HSR")


def test_make_restaurant_id_is_stable_and_sized():
    key = c.dedup_key("Spice Garden", "12, Main Road", "Banashankari")
    assert c.make_restaurant_id(key) == c.make_restaurant_id(key)
    assert len(c.make_restaurant_id(key)) == 10
    assert len(c.make_restaurant_id(key, 16)) == 16
