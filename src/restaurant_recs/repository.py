"""Read access to the processed restaurant data, loaded once per process."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any

import pandas as pd

from restaurant_recs.config import get_settings
from restaurant_recs.models import Restaurant

LIST_COLUMNS = (
    "areas",
    "cuisines",
    "rest_types",
    "listing_types",
    "top_dishes",
    "review_snippets",
)
BUILD_COMMAND = "python -m restaurant_recs.ingestion.build"


class DataNotBuiltError(FileNotFoundError):
    """The processed data files don't exist yet."""


def _require(path: Path) -> Path:
    if not path.exists():
        raise DataNotBuiltError(f"Data not found at {path}. Run `{BUILD_COMMAND}` first.")
    return path


@lru_cache(maxsize=4)
def _load_restaurants(path: Path) -> pd.DataFrame:
    df = pd.read_parquet(_require(path))
    for column in LIST_COLUMNS:  # Parquet lists come back as numpy arrays
        df[column] = df[column].map(list)
    return df


@lru_cache(maxsize=4)
def _load_lookups(path: Path) -> dict[str, Any]:
    return json.loads(_require(path).read_text(encoding="utf-8"))


def load_restaurants(path: Path | None = None) -> pd.DataFrame:
    """All restaurants, one row per restaurant. Cached: treat the result as read-only."""
    return _load_restaurants(path or get_settings().restaurants_path)


def load_lookups(path: Path | None = None) -> dict[str, Any]:
    """Build metadata and dropdown lists written by the ingestion build."""
    return _load_lookups(path or get_settings().lookups_path)


def get_locations(path: Path | None = None) -> list[str]:
    return [item["name"] for item in load_lookups(path)["locations"]]


def get_cuisines(path: Path | None = None) -> list[str]:
    return [item["name"] for item in load_lookups(path)["cuisines"]]


def to_restaurant(row: pd.Series | dict[str, Any]) -> Restaurant:
    """Convert one DataFrame row into a Restaurant (NaN -> None, arrays -> lists)."""
    data = dict(row)
    for key, value in data.items():
        if not isinstance(value, list) and pd.api.types.is_scalar(value) and pd.isna(value):
            data[key] = None
    return Restaurant.model_validate(data)


def clear_cache() -> None:
    """Forget loaded data, e.g. after a rebuild or in tests."""
    _load_restaurants.cache_clear()
    _load_lookups.cache_clear()
