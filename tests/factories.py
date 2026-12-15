"""Small in-memory restaurant data for tests (no Parquet file needed)."""

import hashlib

import pandas as pd

from restaurant_recs.config import Settings
from restaurant_recs.retrieval import Retriever

TIER = {150: "low", 450: "medium", 900: "high"}


def make_row(name, location="Indiranagar", **kw):
    cost = kw.pop("cost", 450)
    row = {
        "restaurant_id": hashlib.sha1(f"{name}|{location}|{kw}".encode()).hexdigest()[:10],
        "name": name,
        "address": f"{name} street",
        "location": location,
        "areas": kw.pop("areas", [location]),
        "cuisines": kw.pop("cuisines", ["North Indian"]),
        "rating": kw.pop("rating", 4.0),
        "votes": kw.pop("votes", 100),
        "cost_for_two": cost,
        "budget_tier": TIER.get(cost),
        "rest_types": kw.pop("rest_types", ["Casual Dining"]),
        "listing_types": kw.pop("listing_types", ["Dine-out"]),
        "online_order": kw.pop("online_order", False),
        "book_table": kw.pop("book_table", False),
        "top_dishes": kw.pop("top_dishes", []),
        "review_snippets": kw.pop("review_snippets", []),
    }
    assert not kw, kw
    return row


def frame(rows):
    df = pd.DataFrame(rows)
    df["rating"] = df["rating"].astype(float)
    df["cost_for_two"] = df["cost_for_two"].astype("Int64")
    return df


def settings(**kw):
    """Settings without the local .env, so tests never see a real key."""
    values = {
        "groq_api_key": None,
        "min_candidates": 1,
        "top_k_candidates": 20,
        "default_top_n": 1,
        **kw,
    }
    return Settings(_env_file=None, **values)


def retriever(rows, **kw):
    return Retriever(frame(rows), settings(**kw))
