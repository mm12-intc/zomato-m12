"""Web API (Documents/deployment.md §3.2).

    GET  /api/options     what the form needs: locations, cuisines, budget labels, counts
    POST /api/recommend   preferences in, recommendations out

It only translates between HTTP and the existing code: retrieval, the LLM call,
validation and the cache all happen in `Recommender`, and the display text comes from
`ui/formatting.py`, so the page and the Streamlit app say the same things. Text from
the dataset or the model is returned as plain strings; the page must insert it with
`textContent`, never as HTML.

Run locally (serves public/ too):  uvicorn app:app --reload --port 8000
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from functools import lru_cache
from typing import Any

from fastapi import FastAPI, Header, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, ValidationError

from restaurant_recs import repository
from restaurant_recs.config import PROJECT_ROOT, Settings, get_settings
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
log = logging.getLogger(__name__)

TOP_N_MIN, TOP_N_MAX = 3, 10  # the form's slider; the model itself allows 1-10
BUDGETS = (None, "low", "medium", "high")
PUBLIC_DIR = PROJECT_ROOT / "public"

app = FastAPI(
    title="Bangalore Restaurant Finder API",
    docs_url=None,  # no public API explorer on the deployed site
    redoc_url=None,
    openapi_url=None,
)


@lru_cache(maxsize=1)
def get_recommender() -> Recommender:
    """One per process: the data and the system prompt load once per warm instance."""
    return Recommender(settings=get_settings())


class ApiError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


@app.exception_handler(ApiError)
async def _api_error(request: Request, exc: ApiError) -> JSONResponse:
    return _error(exc.status, exc.message)


@app.exception_handler(RequestValidationError)
async def _bad_request_body(request: Request, exc: RequestValidationError) -> JSONResponse:
    # A body the page would never send (wrong types, unknown fields).
    return _error(422, "; ".join(e["msg"] for e in exc.errors()))


@app.exception_handler(repository.DataNotBuiltError)
async def _no_data(request: Request, exc: Exception) -> JSONResponse:  # E4.30
    log.error("Restaurant data missing: %s", exc)
    return _error(500, "Restaurant data not found.")


@app.exception_handler(PromptNotFoundError)
async def _no_prompt(request: Request, exc: Exception) -> JSONResponse:
    log.error("System prompt missing: %s", exc)
    return _error(500, "The app is misconfigured.")


@app.exception_handler(Exception)
async def _unexpected(request: Request, exc: Exception) -> JSONResponse:
    log.exception("Unexpected error on %s", request.url.path)  # no stack trace to the user
    return _error(500, "Something went wrong. Please try again.")


# ---------------------------------------------------------------------- options


@app.get("/api/options")
def options() -> JSONResponse:
    settings = get_settings()
    lookups = repository.load_lookups()
    cuisines = [item["name"] for item in lookups["cuisines"]]
    body = {
        "restaurant_count": lookups["restaurant_count"],
        # E1.63: a neighbourhood where nothing has a rating yet never gives useful results.
        "locations": [item["name"] for item in lookups["locations"] if item["rated"] > 0],
        "cuisines": cuisines,
        "featured_cuisines": [c for c in fmt.FEATURED_CUISINES if c in cuisines],
        "budgets": [{"value": b, "label": fmt.budget_label(b, settings)} for b in BUDGETS],
        "max_extras_chars": MAX_EXTRAS_CHARS,
        "top_n": {"min": TOP_N_MIN, "max": TOP_N_MAX, "default": settings.default_top_n},
        "access_code_required": settings.access_code is not None,
    }
    # The lists only change when the data is rebuilt and redeployed.
    return JSONResponse(body, headers={"Cache-Control": "public, max-age=3600"})


# ---------------------------------------------------------------------- recommend


class RecommendRequest(BaseModel):
    """The form as the page sends it. Loosely typed on purpose: `UserPreferences` does
    the real checks, so the messages match the Streamlit app's."""

    model_config = ConfigDict(extra="forbid")

    location: str | None = None
    budget: str | None = None
    cuisines: list[str] = []
    min_rating: float = 0.0
    extras: str = ""
    top_n: int | None = None


def _check_access(settings: Settings, given: str | None) -> None:
    expected = settings.access_code
    if expected is None:
        return
    if given is None or not hmac.compare_digest(
        given.encode("utf-8"), expected.get_secret_value().encode("utf-8")
    ):
        raise ApiError(401, "Wrong access code.")


def _preferences(body: RecommendRequest, settings: Settings) -> UserPreferences:
    if not (body.location or "").strip():  # E4.01: no call to the back end
        raise ApiError(422, "Please choose a location.")
    values = body.model_dump()
    values["top_n"] = body.top_n if body.top_n is not None else settings.default_top_n
    try:
        return UserPreferences(**values)
    except ValidationError as exc:
        raise ApiError(422, "; ".join(e["msg"] for e in exc.errors())) from None


def card(rec: Recommendation, whole_list_is_fallback: bool) -> dict[str, Any]:
    r = rec.restaurant
    return {
        "rank": rec.rank,
        "name": r.name,
        "source": rec.source,
        # A top-up among AI picks (E4.18); not shown when the whole list is fallback.
        "also_worth_considering": rec.source == "fallback" and not whole_list_is_fallback,
        "cuisines": fmt.join_dot(r.cuisines) or "Cuisine not listed",
        "details": fmt.details_text(r),
        "rating": fmt.rating_text(r),
        "rated": r.rating is not None,
        "cost": fmt.cost_text(r),
        "explanation_label": "Why we picked it" if rec.source == "llm" else "At a glance",
        "explanation": rec.explanation,
        "caveats": rec.caveats,
    }


def result_payload(
    prefs: UserPreferences, result: RecommendationResult, settings: Settings
) -> dict[str, Any]:
    return {
        "location": prefs.location,
        "top_n": prefs.top_n,
        "summary": result.summary,
        "notice": fmt.fallback_notice(result.fallback_reason) if result.used_fallback else None,
        "relaxations": result.relaxations,
        "loosen_suggestions": fmt.loosen_suggestions(prefs) if result.is_empty else [],
        "recommendations": [card(r, result.used_fallback) for r in result.recommendations],
        "how_we_picked": {
            "filters": [
                {"label": label, "value": value}
                for label, value in fmt.filters_summary(prefs, settings)
            ],
            "candidate_count": result.candidate_count,
            "candidates_sent": result.candidates_sent,
            "ranking": fmt.ranking_text(result, settings),
        },
    }


@app.post("/api/recommend")
def recommend(
    body: RecommendRequest,
    x_access_code: str | None = Header(default=None),
) -> dict[str, Any]:
    settings = get_settings()
    _check_access(settings, x_access_code)
    prefs = _preferences(body, settings)
    try:
        result = get_recommender().recommend(prefs)
    except InvalidPreferenceError as exc:  # unknown location or cuisine
        raise ApiError(400, str(exc)) from None
    return result_payload(prefs, result, settings)


# ---------------------------------------------------------------------- local only


def _vercel_headers() -> dict[str, str]:
    """The site-wide headers from vercel.json, so a local run sends the same ones."""
    path = PROJECT_ROOT / "vercel.json"
    if not path.is_file():
        return {}
    rules = json.loads(path.read_text(encoding="utf-8")).get("headers", [])
    return {h["key"]: h["value"] for rule in rules for h in rule.get("headers", [])}


if not os.environ.get("VERCEL") and PUBLIC_DIR.is_dir():
    # On Vercel the CDN serves public/ and adds the vercel.json headers; Vercel's guide
    # says not to mount it there. Locally, the API serves the page itself.
    LOCAL_HEADERS = _vercel_headers()

    @app.middleware("http")
    async def _local_headers(request: Request, call_next):  # type: ignore[no-untyped-def]
        response = await call_next(request)
        for key, value in LOCAL_HEADERS.items():
            response.headers.setdefault(key, value)
        return response

    app.mount("/", StaticFiles(directory=PUBLIC_DIR, html=True), name="site")
