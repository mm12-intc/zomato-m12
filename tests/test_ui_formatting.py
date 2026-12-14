import pytest

from factories import make_row, settings
from restaurant_recs.models import UserPreferences
from restaurant_recs.repository import to_restaurant
from restaurant_recs.ui import formatting as fmt


def restaurant(**kw):
    return to_restaurant(make_row("Test", **kw))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Plain words", "Plain words"),
        ("*bold* _it_ # [x](y)", r"\*bold\* \_it\_ \# \[x\]\(y\)"),  # E4.20
        ("Costs $5 and $6", r"Costs \$5 and \$6"),  # no LaTeX
        ("<b>hi</b>", r"\<b\>hi\</b\>"),
        (":red[alert] :smile:", r"\:red\[alert\] \:smile\:"),  # Streamlit directives
        ("Café ₹900", "Café ₹900"),  # E4.14
        (None, ""),
    ],
)
def test_plain_escapes_formatting(text, expected):
    assert fmt.plain(text) == expected


def test_plain_breaks_links():  # E4.21
    out = fmt.plain("See https://example.com or www.example.com")
    assert "https://" not in out.replace("\\", "")
    assert "www." not in out.replace("\\", "")
    assert out.replace("​", "").replace("\\", "") == "See https://example.com or www.example.com"


def test_rating_text():  # E4.10, E4.12
    assert fmt.rating_text(restaurant(rating=4.3, votes=1520)) == "★ 4.3 (1,520 votes)"
    assert fmt.rating_text(restaurant(rating=4.0, votes=1)) == "★ 4.0 (1 vote)"
    assert fmt.rating_text(restaurant(rating=3.5, votes=0)) == "★ 3.5 (no votes)"
    assert fmt.rating_text(restaurant(rating=None)) == "Not yet rated"


def test_cost_text():  # E4.11
    assert fmt.cost_text(restaurant(cost=900)) == "₹900 for two"
    assert fmt.cost_text(restaurant(cost=None)) == "Cost not available"


def test_details_text():
    r = restaurant(rest_types=["Casual Dining", "Bar", "Cafe"], book_table=True, online_order=True)
    assert (
        fmt.details_text(r) == "Casual Dining · Bar · Indiranagar · Table booking · Online orders"
    )
    assert fmt.details_text(restaurant(rest_types=[])) == "Indiranagar"


def test_budget_labels():
    s = settings()
    assert [fmt.budget_label(t, s) for t in (None, "low", "medium", "high")] == [
        "Any",
        "Low (up to ₹300)",
        "Medium (₹301–600)",
        "High (over ₹600)",
    ]


def test_fallback_notice_mentions_demand_only_for_rate_limits():
    assert "High demand" in fmt.fallback_notice("rate_limit")
    assert "unavailable" in fmt.fallback_notice("connection")
    assert "High demand" not in fmt.fallback_notice("config")


def test_loosen_suggestions():  # E4.16
    strict = UserPreferences(location="X", budget="low", cuisines=["Thai"], min_rating=4.5)
    assert fmt.loosen_suggestions(strict) == [
        "lower the minimum rating",
        "set the budget to Any",
        "remove a cuisine or choose a more common one",
        "try a nearby, busier neighbourhood",
    ]
    assert fmt.loosen_suggestions(UserPreferences(location="X")) == [
        "try a nearby, busier neighbourhood"
    ]


def test_filters_summary():
    prefs = UserPreferences(location="Indiranagar", cuisines=["Italian", "Thai"])
    assert dict(fmt.filters_summary(prefs, settings())) == {
        "Location": "Indiranagar",
        "Budget": "Any",
        "Cuisines": "Italian, Thai",
        "Minimum rating": "Any",
        "Additional preferences": "None",
    }
