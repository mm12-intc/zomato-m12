"""Tests for the web API (Documents/deployment.md §3.8), on the real built data. No
network: the Groq key is removed, so the recommender takes its no-LLM fallback, or
`recommend` is replaced."""

import importlib.util
import re

import pytest
from fastapi.testclient import TestClient

from factories import make_row
from restaurant_recs import config, recommender, repository
from restaurant_recs.config import PROJECT_ROOT, get_settings
from restaurant_recs.models import Recommendation, RecommendationResult
from restaurant_recs.repository import to_restaurant
from restaurant_recs.web import api

pytestmark = pytest.mark.skipif(
    not get_settings().restaurants_path.exists(),
    reason="needs the built data: python -m restaurant_recs.ingestion.build",
)


def reset() -> None:
    config.get_settings.cache_clear()
    api.get_recommender.cache_clear()


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")  # overrides .env: no key, so no network
    monkeypatch.setenv("ACCESS_CODE", "")
    monkeypatch.delenv("VERCEL", raising=False)
    reset()
    yield TestClient(api.app)
    reset()


def search(client, headers=None, **values):
    body = {"location": "Indiranagar", **values}
    return client.post("/api/recommend", json=body, headers=headers or {})


def fake_result(recommendations, **kw):
    return RecommendationResult(
        recommendations=recommendations,
        summary=kw.pop("summary", None),
        relaxations=kw.pop("relaxations", []),
        candidate_count=len(recommendations),
        model=kw.pop("model", None),
        prompt_version="system_v2",
        latency_ms=10,
        **kw,
    )


def replace_recommend(monkeypatch, result):
    monkeypatch.setattr(recommender.Recommender, "recommend", lambda self, prefs: result)


# ---------------------------------------------------------------------- options


def test_options(client):
    response = client.get("/api/options")
    assert response.status_code == 200
    assert "max-age" in response.headers["cache-control"]
    body = response.json()
    assert body["restaurant_count"] == 12450
    assert "Indiranagar" in body["locations"]
    assert "Jakkur" not in body["locations"]  # no rated restaurants (E1.63)
    assert set(body["featured_cuisines"]) <= set(body["cuisines"])
    assert len(body["featured_cuisines"]) == 6
    assert [b["value"] for b in body["budgets"]] == [None, "low", "medium", "high"]
    assert body["budgets"][1]["label"] == "Low (up to ₹300)"
    assert body["max_extras_chars"] == 500
    assert body["top_n"] == {"min": 3, "max": 10, "default": 5}
    assert body["access_code_required"] is False


# ---------------------------------------------------------------------- recommend


def test_fallback_search_on_real_data(client):  # E4.17
    response = search(client, cuisines=["Italian"], budget="medium", min_rating=4.0)
    assert response.status_code == 200
    body = response.json()
    assert body["location"] == "Indiranagar"
    assert "AI explanations are unavailable" in body["notice"]
    cards = body["recommendations"]
    assert [c["rank"] for c in cards] == [1, 2, 3, 4, 5]
    first = cards[0]
    assert first["source"] == "fallback" and first["explanation_label"] == "At a glance"
    assert first["also_worth_considering"] is False  # the whole list is fallback
    assert first["rating"].startswith("★") and "₹" in first["cost"]
    assert "Italian" in first["cuisines"]
    how = body["how_we_picked"]
    assert how["ranking"] == "AI ranking unavailable (config)."
    assert {"label": "Location", "value": "Indiranagar"} in how["filters"]
    assert how["candidate_count"] >= 5


def test_llm_cards_text_is_returned_unchanged(client, monkeypatch):  # E4.18, E4.20
    llm_pick = to_restaurant(make_row("<b>Star</b> Cafe", rating=None, cost=None))
    top_up = to_restaurant(make_row("Backup Place"))
    result = fake_result(
        [
            Recommendation(
                rank=1,
                restaurant=llm_pick,
                explanation="Great [link](x) <script>alert(1)</script>.",
                caveats="Busy.",
                source="llm",
            ),
            Recommendation(rank=2, restaurant=top_up, explanation="Rated 4.0.", source="fallback"),
        ],
        summary="Two good options.",
        relaxations=["Widened budget from low to low or medium"],
        model="openai/gpt-oss-20b",
    )
    replace_recommend(monkeypatch, result)
    body = search(client).json()
    assert body["notice"] is None
    assert body["summary"] == "Two good options."
    assert body["relaxations"] == ["Widened budget from low to low or medium"]
    first, second = body["recommendations"]
    # Raw text: the page inserts it with textContent, so no escaping here.
    assert first["name"] == "<b>Star</b> Cafe"
    assert first["explanation"] == "Great [link](x) <script>alert(1)</script>."
    assert first["explanation_label"] == "Why we picked it"
    assert first["rating"] == "Not yet rated" and first["rated"] is False  # E4.10
    assert first["cost"] == "Cost not available"  # E4.11
    assert first["caveats"] == "Busy."
    assert second["also_worth_considering"] is True
    assert body["how_we_picked"]["ranking"].startswith("Ranked by openai/gpt-oss-20b")


def test_empty_result_gives_suggestions(client, monkeypatch):  # E4.16
    replace_recommend(
        monkeypatch, fake_result([], relaxations=["Lowered minimum rating from 4.5 to 4.0"])
    )
    body = search(client, min_rating=4.5, budget="low").json()
    assert body["recommendations"] == []
    assert "lower the minimum rating" in body["loosen_suggestions"]
    assert "set the budget to Any" in body["loosen_suggestions"]


def test_default_number_of_results(client, monkeypatch):
    seen = []
    monkeypatch.setattr(
        recommender.Recommender,
        "recommend",
        lambda self, prefs: seen.append(prefs) or fake_result([]),
    )
    search(client)
    assert seen[0].top_n == 5

    search(client, extras="x" * 600)  # long pastes are cut, not rejected (E2.08)
    assert len(seen[1].extras) == 500


@pytest.mark.parametrize(
    ("body", "status", "message"),
    [
        ({"location": ""}, 422, "Please choose a location."),  # E4.01
        ({"location": None}, 422, "Please choose a location."),
        ({"min_rating": 9}, 422, "less than or equal to 5"),
        ({"budget": "cheap"}, 422, "'low', 'medium' or 'high'"),
        ({"surprise": 1}, 422, "Extra inputs are not permitted"),
        ({"cuisines": ["Klingon"]}, 400, "Unknown cuisine"),
        ({"location": "Atlantis"}, 400, "Atlantis"),
    ],
)
def test_bad_input_gives_a_message_not_a_trace(client, body, status, message):
    response = client.post("/api/recommend", json={"location": "Indiranagar", **body})
    assert response.status_code == status
    assert message in response.json()["error"]


def test_missing_data_is_a_clear_500(client, monkeypatch):  # E4.30
    def no_data(**kwargs):
        raise repository.DataNotBuiltError("no parquet")

    monkeypatch.setattr(api, "Recommender", no_data)  # what loading the data raises
    api.get_recommender.cache_clear()
    response = search(client)
    assert response.status_code == 500
    assert response.json() == {"error": "Restaurant data not found."}


def test_unexpected_error_is_hidden(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "")
    reset()

    def boom(self, prefs):
        raise RuntimeError("secret internals")

    monkeypatch.setattr(recommender.Recommender, "recommend", boom)
    client = TestClient(api.app, raise_server_exceptions=False)
    response = search(client)
    assert response.status_code == 500
    assert response.json() == {"error": "Something went wrong. Please try again."}
    reset()


# ---------------------------------------------------------------------- access code


def test_access_code(client, monkeypatch):
    monkeypatch.setenv("ACCESS_CODE", "open sesame")
    reset()
    replace_recommend(monkeypatch, fake_result([]))
    assert client.get("/api/options").json()["access_code_required"] is True
    assert search(client).status_code == 401
    assert search(client, headers={"X-Access-Code": "wrong"}).status_code == 401
    assert search(client, headers={"X-Access-Code": "open sesame"}).status_code == 200


# ---------------------------------------------------------------------- serving


def test_page_and_headers_served_locally(client):
    page = client.get("/")
    assert page.status_code == 200
    assert "Bangalore Restaurant Finder" in page.text
    assert "script-src 'self'" in page.headers["content-security-policy"]
    assert client.get("/app.js").status_code == 200
    # The API responses carry the same headers locally as on Vercel.
    assert "content-security-policy" in client.get("/api/options").headers


def test_page_has_no_inline_script_or_style():
    # The Content-Security-Policy in vercel.json allows neither.
    html = (PROJECT_ROOT / "public" / "index.html").read_text(encoding="utf-8")
    assert "<script>" not in html and "<style" not in html and " style=" not in html
    assert not re.search(r"\son[a-z]+\s*=", html)  # no onclick=… handlers


def test_page_never_inserts_html():
    js = (PROJECT_ROOT / "public" / "app.js").read_text(encoding="utf-8")
    for sink in (".innerHTML", ".outerHTML", "insertAdjacentHTML(", "document.write("):
        assert sink not in js


def test_vercel_entrypoint_exposes_the_app():
    spec = importlib.util.spec_from_file_location("vercel_entry", PROJECT_ROOT / "app.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.app is api.app
