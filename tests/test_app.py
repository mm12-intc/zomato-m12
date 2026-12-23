"""Smoke tests for the Streamlit app on the real built data. No network: the Groq key
is removed, so the recommender takes its no-LLM fallback, or `recommend` is replaced."""

import pytest
import streamlit as st

from factories import make_row
from restaurant_recs import config, recommender
from restaurant_recs.config import PROJECT_ROOT, get_settings
from restaurant_recs.models import Recommendation, RecommendationResult
from restaurant_recs.repository import to_restaurant

APP = str(PROJECT_ROOT / "src" / "restaurant_recs" / "ui" / "app.py")

pytestmark = pytest.mark.skipif(
    not get_settings().restaurants_path.exists(),
    reason="needs the built data: python -m restaurant_recs.ingestion.build",
)

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


@pytest.fixture
def app(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")  # overrides .env: no key, so no network
    config.get_settings.cache_clear()
    st.cache_resource.clear()
    st.cache_data.clear()
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception
    yield at
    config.get_settings.cache_clear()
    st.cache_resource.clear()


def submit(at, location="Indiranagar", **values):
    if location:
        at.selectbox[0].set_value(location)
    if "cuisines" in values:  # cuisines without a chip of their own
        at.multiselect(key="cuisine_more").set_value(values["cuisines"])
    at.sidebar.button[0].click()  # "Get recommendations"; the welcome tiles are buttons too
    at.run()
    assert not at.exception
    return at


def texts(elements):
    return " ".join(str(e.value) for e in elements)


def test_app_loads_with_form_and_welcome(app):
    assert "Bangalore Restaurant Finder" in app.title[0].value
    assert "Jakkur" not in app.selectbox[0].options  # no rated restaurants (E1.63)
    assert "Indiranagar" in app.selectbox[0].options
    assert "restaurants" in texts(app.markdown)


def test_no_location_shows_inline_error(app):  # E4.01
    submit(app, location=None)
    assert "Please choose a location" in texts(app.error)


def test_fallback_cards_when_llm_unavailable(app):  # E4.17
    submit(app, cuisines=["Italian"])
    assert "AI explanations are unavailable" in texts(app.warning)
    markdown = texts(app.markdown)
    for rank in range(1, 6):
        assert f"#{rank} " in markdown
    assert "At a glance" in markdown
    assert "₹" in markdown and "★" in markdown
    assert app.expander and app.expander[0].label == "How we picked these"


def fake_result(recommendations, **kw):
    return RecommendationResult(
        recommendations=recommendations,
        summary=kw.pop("summary", None),
        relaxations=kw.pop("relaxations", []),
        candidate_count=len(recommendations),
        model=kw.pop("model", None),
        prompt_version="system_v1",
        latency_ms=10,
        **kw,
    )


def test_mixed_cards_summary_and_relaxations(app, monkeypatch):  # E4.18, E4.20
    llm_pick = to_restaurant(make_row("*Star* Cafe", rating=None, cost=None))
    top_up = to_restaurant(make_row("Backup Place"))
    result = fake_result(
        [
            Recommendation(
                rank=1,
                restaurant=llm_pick,
                explanation="Great [link](x).",
                caveats="Busy.",
                source="llm",
            ),
            Recommendation(rank=2, restaurant=top_up, explanation="Rated 4.0.", source="fallback"),
        ],
        summary="Two good options.",
        relaxations=["Widened budget from low to low or medium"],
        model="openai/gpt-oss-120b",
    )
    monkeypatch.setattr(recommender.Recommender, "recommend", lambda self, prefs: result)
    submit(app)
    markdown = texts(app.markdown)
    assert "Two good options" in markdown
    assert r"\*Star\* Cafe" in markdown  # shown literally, not as bold
    assert "Not yet rated" in markdown and "Cost not available" in markdown  # E4.10, E4.11
    assert "Also worth considering" in texts(app.caption)
    assert "Widened budget" in texts(app.info)
    assert "Only 2 matches found" in texts(app.caption)  # E4.15


def test_empty_state(app, monkeypatch):  # E4.16
    result = fake_result([], relaxations=["Lowered minimum rating from 4.5 to 4.0"])
    monkeypatch.setattr(recommender.Recommender, "recommend", lambda self, prefs: result)
    submit(app)
    assert "No restaurants match" in texts(app.warning)
    assert "Lowered minimum rating" in texts(app.markdown)
    assert "lower the minimum rating" in texts(app.markdown)


def test_welcome_tile_fills_form_and_chips_join_more_box(app, monkeypatch):
    asked = []

    def fake_recommend(self, prefs):
        asked.append(prefs)
        return fake_result([])

    monkeypatch.setattr(recommender.Recommender, "recommend", fake_recommend)
    app.button(key="preset-coffee-pick").click()
    app.run()
    assert not app.exception
    assert not asked  # a tile fills the form, it doesn't search
    assert app.pills(key="cuisine_pills").value == ["Cafe"]
    assert app.text_input(key="extras").value == "good filter coffee"

    submit(app, cuisines=["Italian"])
    assert asked[-1].cuisines == ["Cafe", "Italian"]
    assert asked[-1].extras == "good filter coffee"


def test_cached_answer_is_labelled(app, monkeypatch):
    rec = Recommendation(
        rank=1, restaurant=to_restaurant(make_row("Cafe")), explanation="Good.", source="llm"
    )
    result = fake_result([rec], model="openai/gpt-oss-20b", cached=True)
    monkeypatch.setattr(recommender.Recommender, "recommend", lambda self, prefs: result)
    submit(app)
    assert "reused from an identical request in the last 10 minutes" in texts(app.caption)
