"""Streamlit app (architecture §5.3, §5.9).

Run from the project folder:
    streamlit run src/restaurant_recs/ui/app.py

The look follows the Stitch design (dark theme, orange accent): colours and fonts are in
.streamlit/config.toml, layout details in theme.css next to this file.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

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

st.set_page_config(
    page_title="Bangalore Restaurant Finder", page_icon=":material/restaurant:", layout="wide"
)
# Static CSS from our own file; no dataset or model text ever goes through st.html.
st.html(f"<style>{(Path(__file__).parent / 'theme.css').read_text(encoding='utf-8')}</style>")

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
# Shown as chips, as in the design; every other cuisine is in the "More cuisines" box.
FEATURED_CUISINES = [
    c
    for c in ("South Indian", "North Indian", "Chinese", "Cafe", "Biryani", "Desserts")
    if c in CUISINES
]
OTHER_CUISINES = [c for c in CUISINES if c not in FEATURED_CUISINES]


@dataclass(frozen=True)
class Preset:
    """A welcome-screen tile that fills in the form (it doesn't search by itself)."""

    key: str
    icon: str
    title: str
    description: str
    cuisine: str
    extras: str = ""


PRESETS = [
    Preset(
        "dosa",
        "bakery_dining",
        "Dosa",
        "Crisp benne & masala dosas across old-school darshinis",
        "South Indian",
    ),
    Preset(
        "coffee",
        "local_cafe",
        "Coffee",
        "Strong brass-tumbler filter kaapi & single-estate brews",
        "Cafe",
        extras="good filter coffee",
    ),
    Preset(
        "biryani",
        "rice_bowl",
        "Biryani",
        "Fragrant donne, Ambur & Hyderabadi handi classics",
        "Biryani",
    ),
    Preset(
        "cafe",
        "storefront",
        "Cafe",
        "Tree-lined garden patios, bakeries & quiet work spots",
        "Cafe",
    ),
]


def budget_option(tier: str | None) -> str:
    """'Low :gray[(up to ₹300)]': the range in muted text, as in the design."""
    name, _, detail = fmt.budget_label(tier, settings).partition(" (")
    return f"{name} :gray[({detail}]" if detail else name


def apply_preset(preset: Preset) -> None:
    """Tile click: add its cuisine to the chips (or the "More" box), and its wish to
    "Anything else?" if that's still empty. Runs before the form is drawn."""
    if preset.cuisine in FEATURED_CUISINES:
        key = "cuisine_pills"
    elif preset.cuisine in OTHER_CUISINES:
        key = "cuisine_more"
    else:
        return
    picked = list(st.session_state.get(key) or [])
    if preset.cuisine not in picked:
        st.session_state[key] = [*picked, preset.cuisine]
    if preset.extras and not st.session_state.get("extras"):
        st.session_state.extras = preset.extras


# ---------------------------------------------------------------------- form


def preferences_form() -> dict | None:
    """The sidebar form. Returns the raw values when submitted, else None."""
    with st.sidebar.container(key="sidebar-intro", gap="small"):
        st.subheader("What are you looking for?", anchor=False)
        st.caption(
            f"Filter {lookups['restaurant_count']:,} Bangalore spots, "
            f"then let AI rank your top picks."
        )
    with st.sidebar.form("preferences", border=False):
        location = st.selectbox(
            "Location",
            LOCATIONS,
            index=None,
            placeholder="Choose a Bangalore neighbourhood",
            help="Type to search.",
            key="location",
        )
        budget = st.radio(
            "Budget for two",
            BUDGETS,
            format_func=budget_option,
            key="budget",
        )
        featured = st.pills(
            "Cuisine",
            FEATURED_CUISINES,
            selection_mode="multi",
            key="cuisine_pills",
            help="Pick any number. Leave all off for any cuisine.",
        )
        more = st.multiselect(
            "More cuisines",
            OTHER_CUISINES,
            placeholder="More cuisines",
            label_visibility="collapsed",
            key="cuisine_more",
        )
        min_rating = st.slider(
            "Minimum rating",
            0.0,
            5.0,
            3.5,
            step=0.5,
            format="%.1f",
            help="Set to 0 to include new places that have no rating yet.",
        )
        extras = st.text_input(
            "Anything else?",
            max_chars=MAX_EXTRAS_CHARS,  # E4.05
            placeholder="e.g. family-friendly, quick service, outdoor seating",
            key="extras",
        )
        top_n = st.slider("Number of results", 3, 10, settings.default_top_n)
        submitted = st.form_submit_button("Get recommendations", type="primary", width="stretch")
    if not submitted:
        return None
    return {
        "location": location,
        "budget": budget,
        "cuisines": [*(featured or []), *more],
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
    with st.container(border=True, key=f"card-{rec.rank}"):
        left, right = st.columns([3, 1])
        with left:
            st.markdown(f"#### #{rec.rank}  {fmt.plain(r.name)}")
            if rec.source == "fallback" and not whole_list_is_fallback:
                st.caption("Also worth considering")  # E4.18
            st.markdown(fmt.plain(fmt.join_dot(r.cuisines) or "Cuisine not listed"))
            st.caption(fmt.plain(fmt.details_text(r)))
        with right:
            rating_colour = "orange" if r.rating is not None else "gray"
            st.markdown(
                f":{rating_colour}[**{fmt.plain(fmt.rating_text(r))}**]", text_alignment="right"
            )
            st.markdown(f":gray[{fmt.plain(fmt.cost_text(r))}]", text_alignment="right")
        if rec.source == "llm":
            st.markdown(
                f":material/auto_awesome: **Why we picked it:** {fmt.plain(rec.explanation)}"
            )
        else:
            st.markdown(f"**At a glance:** {fmt.plain(rec.explanation)}")
        if rec.caveats:
            st.markdown(f":orange[:material/info:] *Note:* {fmt.plain(rec.caveats)}")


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
    with st.container(key="results-heading"):
        st.subheader(f"Restaurants for you in {fmt.plain(prefs.location)}", anchor=False)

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
        st.markdown(f":green[:material/auto_awesome:] {fmt.plain(result.summary)}")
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


def preset_tile(preset: Preset) -> None:
    with st.container(key=f"preset-{preset.key}-tile", gap=None):
        with st.container(key=f"preset-{preset.key}-icon"):
            st.markdown(f":material/{preset.icon}:")
        with st.container(key=f"preset-{preset.key}-text", gap=None):
            st.markdown(preset.title)
            st.caption(preset.description)
        # Laid over the whole card by theme.css, so the card is the button.
        st.button(
            preset.title,
            key=f"preset-{preset.key}-pick",
            on_click=apply_preset,
            args=(preset,),
        )


def welcome() -> None:
    with st.container(key="welcome"):
        st.subheader("Find restaurants in Bangalore that fit your taste and budget.", anchor=False)
        st.markdown(
            f"Choose a neighbourhood and your preferences on the left. We search "
            f"{lookups['restaurant_count']:,} restaurants, and an AI picks and explains the "
            f"best matches."
        )
    for column, preset in zip(st.columns(len(PRESETS)), PRESETS, strict=True):
        with column:
            preset_tile(preset)


def app_header() -> None:
    with st.container(
        key="app-header",
        horizontal=True,
        horizontal_alignment="distribute",
        vertical_alignment="center",
    ):
        with st.container(horizontal=True, vertical_alignment="center", width="content"):
            with st.container(key="brand-icon", width="content"):
                st.markdown(":material/restaurant:")
            st.title("Bangalore Restaurant Finder", anchor=False, width="content")
        st.badge("Powered by AI · Bangalore only", icon=":material/auto_awesome:", color="green")


def footnote() -> None:
    with st.container(key="footnote"):
        st.caption(
            "Data: a Zomato snapshot of Bangalore restaurants (Hugging Face). "
            "Ratings and prices may have changed since."
        )


# ---------------------------------------------------------------------- page

app_header()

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

footnote()
