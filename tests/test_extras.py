import pytest

from restaurant_recs.extras import Signal, match_ratio, matches, parse_extras

S = Signal


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("", set()),  # E2.40
        ("family-friendly, romantic", set()),  # E2.47: unmapped text gives no signals
        ("quick service", {S.QUICK_SERVICE}),
        ("Home Delivery please", {S.DELIVERY}),
        ("book a table for 4", {S.TABLE_BOOKING}),
        ("buffets and drinks", {S.BUFFET, S.DRINKS}),
        ("Cafés", {S.CAFE}),  # E2.43: accents and plurals
        ("good coffee and desserts", {S.CAFE, S.DESSERT}),
        # E2.41: keywords inside other words don't count
        ("breakfast", set()),
        ("barbecue", set()),
        ("vegetable curry", set()),
        ("sweetcorn soup", set()),
        ("bookstore nearby", set()),
    ],
)
def test_parse_extras(text, expected):
    assert parse_extras(text) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("no buffet", set()),
        ("not a bar", set()),
        ("avoid fast food", set()),
        ("don't want delivery", set()),
        ("no bar or pub", set()),
        ("without drinks, quick service", {S.QUICK_SERVICE}),
        ("no buffet but quick", {S.QUICK_SERVICE}),
        ("no buffet. desserts", {S.DESSERT}),
        ("buffet, not a bar", {S.BUFFET}),
    ],
)
def test_negation(text, expected):  # E2.42
    assert parse_extras(text) == expected


def test_signal_mentioned_twice_counts_if_any_mention_is_positive():
    assert parse_extras("not a bar, but a good bar") == {S.DRINKS}


def _row(**overrides):
    row = {
        "rest_types": [],
        "listing_types": [],
        "cuisines": [],
        "online_order": False,
        "book_table": False,
    }
    row.update(overrides)
    return row


@pytest.mark.parametrize(
    ("signal", "row"),
    [
        (S.QUICK_SERVICE, _row(rest_types=["Quick Bites"])),
        (S.QUICK_SERVICE, _row(rest_types=["Food Court"])),
        (S.DELIVERY, _row(online_order=True)),
        (S.TABLE_BOOKING, _row(book_table=True)),
        (S.BUFFET, _row(listing_types=["Buffet"])),
        (S.DRINKS, _row(listing_types=["Drinks & nightlife"])),
        (S.DRINKS, _row(rest_types=["Microbrewery"])),
        (S.CAFE, _row(rest_types=["Cafe"])),
        (S.CAFE, _row(cuisines=["Coffee"])),
        (S.DESSERT, _row(rest_types=["Dessert Parlor"])),
    ],
)
def test_matches(signal, row):
    assert matches(row, signal)
    assert not matches(_row(), signal)


def test_match_ratio():
    row = _row(online_order=True, rest_types=["Quick Bites"])
    assert match_ratio(row, []) == 0.0
    assert match_ratio(row, [S.DELIVERY, S.QUICK_SERVICE]) == 1.0
    assert match_ratio(row, [S.DELIVERY, S.BUFFET]) == 0.5
    assert match_ratio(row, [S.BUFFET]) == 0.0
