"""Streamlit app (architecture §5.3, §5.9).

Run from the project folder:
    streamlit run src/restaurant_recs/ui/app.py
"""

from __future__ import annotations

import logging

import streamlit as st
from pydantic import ValidationError

from restaurant_recs import repository
from restaurant_recs.config import get_settings
from restaurant_recs.models import (
    MAX_EXTRAS_CHARS,
    Recommendation,
    RecommendationResult,
    UserPreferences,
)
from restaurant_recs.prompting import PromptNotFoundError
from restaurant_recs.recommender import Recommender
from restaurant_recs.retrieval import InvalidPreferenceError
from restaurant_recs.ui import formatting as fmt

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

st.set_page_config(page_title="Bangalore Restaurant Finder", page_icon="🍽️", layout="wide")

settings = get_settings()


# ---------------------------------------------------------------------- data


@st.cache_resource(show_spinner="Loading restaurant data…")
def load_recommender() -> Recommender:
    """Data, lookups and the system prompt, loaded once per server process (E4.32:
    restart the app after rebuilding the data)."""
    return Recommender(settings=settings)


@st.cache_data
def load_lookups() -> dict:
    return repository.load_lookups()


try:
    recommender = load_recommender()
    lookups = load_lookups()
except repository.DataNotBuiltError:  # E4.30
    st.error(
        "Restaurant data not found. Build it first by running "
        "`python -m restaurant_recs.ingestion.build` in the project folder, then reload."
    )
    st.stop()
except PromptNotFoundError as exc:
    st.error(f"The app is misconfigured: {exc}")
    st.stop()

# E1.63: a neighbourhood where nothing has a rating yet would never give useful results.
LOCATIONS = [item["name"] for item in lookups["locations"] if item["rated"] > 0]
CUISINES = [item["name"] for item in lookups["cuisines"]]
BUDGETS = [None, "low", "medium", "high"]


# ---------------------------------------------------------------------- form


def preferences_form() -> dict | None:
    """The sidebar form. Returns the raw values when submitted, else None."""
    with st.sidebar.form("preferences"):
        st.header("What are you looking for?")
        location = st.selectbox(
            "Location",
            LOCATIONS,
            index=None,
            placeholder="Choose a Bangalore neighbourhood",
            help="Type to search.",
        )
        budget = st.radio(
            "Budget for two",
            BUDGETS,
            format_func=lambda tier: fmt.budget_label(tier, settings),
        )
        cuisines = st.multiselect("Cuisine", CUISINES, placeholder="Any cuisine")
        min_rating = st.slider(
            "Minimum rating",
            0.0,
            5.0,
            3.5,
            step=0.5,
            help="Set to 0 to include new places that have no rating yet.",
        )
        extras = st.text_input(
            "Anything else?",
            max_chars=MAX_EXTRAS_CHARS,  # E4.05
            placeholder="e.g. family-friendly, quick service, outdoor seating",
        )
        top_n = st.slider("Number of results", 3, 10, settings.default_top_n)
        submitted = st.form_submit_button("Get recommendations", type="primary", width="stretch")
    if not submitted:
        return None
    return {
        "location": location,
        "budget": budget,
        "cuisines": cuisines,
        "min_rating": min_rating,
        "extras": extras,
        "top_n": top_n,
    }


def run_request(values: dict) -> None:
    """Validate, call the recommender, and keep the result with the preferences it
    answers (E4.03), so later reruns show the same thing."""
    if not values["location"]:  # E4.01: no call to the back end
        st.session_state.error = "Please choose a location."
        return
    try:
        prefs = UserPreferences(**values)
    except ValidationError as exc:
        st.session_state.error = "; ".join(e["msg"] for e in exc.errors())
        return

    last = st.session_state.get("last")
    if last and last[0] == prefs and not last[1].used_fallback:
        return  # same question as last time (E4.02): reuse the answer

    try:
        with st.spinner("Finding restaurants…"):
            result = recommender.recommend(prefs)
    except InvalidPreferenceError as exc:
        st.session_state.error = str(exc)
        return
    st.session_state.last = (prefs, result)


# ---------------------------------------------------------------------- results


def card(rec: Recommendation, whole_list_is_fallback: bool) -> None:
    r = rec.restaurant
    with st.container(border=True):
        left, right = st.columns([3, 1])
        with left:
            st.markdown(f"#### #{rec.rank}  {fmt.plain(r.name)}")
            if rec.source == "fallback" and not whole_list_is_fallback:
                st.caption("Also worth considering")  # E4.18
            st.markdown(fmt.plain(fmt.join_dot(r.cuisines) or "Cuisine not listed"))
            st.caption(fmt.plain(fmt.details_text(r)))
        with right:
            st.markdown(f"**{fmt.plain(fmt.rating_text(r))}**")
            st.markdown(fmt.plain(fmt.cost_text(r)))
        label = "Why we picked it" if rec.source == "llm" else "At a glance"
        st.markdown(f"**{label}:** {fmt.plain(rec.explanation)}")
        if rec.caveats:
            st.markdown(f"⚠️ *Note:* {fmt.plain(rec.caveats)}")


def how_we_picked(prefs: UserPreferences, result: RecommendationResult) -> None:
    with st.expander("How we picked these"):
        rows = fmt.filters_summary(prefs, settings)
        st.markdown("\n".join(f"- **{label}:** {fmt.plain(value)}" for label, value in rows))
        st.markdown(
            f"- **Restaurants matching your filters:** {result.candidate_count:,}\n"
            f"- **Shortlist given to the AI:** {result.candidates_sent}"
        )
        if result.relaxations:
            st.markdown("**Filters we loosened:**\n" + fmt.bullet_list(result.relaxations))
        if result.model:
            usage = result.usage
            tokens = (
                f", {usage.prompt_tokens:,} tokens in / {usage.completion_tokens:,} out"
                if usage and usage.prompt_tokens and usage.completion_tokens
                else ""
            )
            if result.cached:
                timing = (
                    f"; reused from an identical request in the last "
                    f"{settings.cache_ttl_seconds / 60:.0f} minutes"
                )
            else:
                timing = f" in {result.latency_ms / 1000:.1f} s{tokens}"
            st.caption(
                fmt.plain(
                    f"Ranked by {result.model} (reasoning effort {settings.llm_reasoning_effort}, "
                    f"prompt {result.prompt_version}){timing}."
                )
            )
        else:
            st.caption(fmt.plain(f"AI ranking unavailable ({result.fallback_reason})."))


def results(prefs: UserPreferences, result: RecommendationResult) -> None:
    st.subheader(f"Restaurants for you in {fmt.plain(prefs.location)}")

    if result.is_empty:  # E4.16
        st.warning("No restaurants match these preferences, even after loosening the filters.")
        if result.relaxations:
            st.markdown("We tried:\n" + fmt.bullet_list(result.relaxations))
        st.markdown("You could " + ", or ".join(fmt.loosen_suggestions(prefs)) + ".")
        how_we_picked(prefs, result)
        return

    if result.used_fallback:  # E4.17
        st.warning(fmt.fallback_notice(result.fallback_reason))
    if result.summary:
        st.markdown(f"✨ {fmt.plain(result.summary)}")
    if result.relaxations:
        st.info(
            "We couldn't find enough exact matches, so we also:\n"
            + fmt.bullet_list(result.relaxations)
        )
    shown = len(result.recommendations)
    if shown < prefs.top_n:  # E4.15
        st.caption(f"Only {shown} {'match' if shown == 1 else 'matches'} found.")

    for rec in result.recommendations:
        card(rec, result.used_fallback)

    how_we_picked(prefs, result)
    if st.button("Try again with different preferences"):
        st.session_state.pop("last", None)
        st.rerun()


def welcome() -> None:
    st.markdown(
        f"Find restaurants in Bangalore that fit your taste and budget. Choose a "
        f"neighbourhood and your preferences on the left. We search "
        f"{lookups['restaurant_count']:,} restaurants, and an AI picks and explains the "
        f"best matches."
    )
    st.caption(
        "Data: a Zomato snapshot of Bangalore restaurants (Hugging Face). "
        "Ratings and prices may have changed since."
    )


# ---------------------------------------------------------------------- page

st.title("🍽️ Bangalore Restaurant Finder")

values = preferences_form()
st.session_state.pop("error", None)
if values is not None:
    run_request(values)

if "error" in st.session_state:  # shown inline, not as a stack trace (E4.01)
    st.session_state.pop("last", None)  # old results would look like answers to the new form
    st.error(fmt.plain(st.session_state.error))

if "last" in st.session_state:
    results(*st.session_state.last)
else:
    welcome()
