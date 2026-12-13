"""Build the cleaned restaurant table from the Hugging Face Zomato dataset.

    python -m restaurant_recs.ingestion.build

Steps: download (cached) -> check schema -> clean -> drop unusable rows -> deduplicate ->
parse dishes and reviews -> assign IDs -> validate -> write restaurants.parquet and
lookups.json (each written to a temp file first, then renamed).
"""

import json
import logging
import os
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
from pydantic import ValidationError

from restaurant_recs.config import Settings, get_settings
from restaurant_recs.ingestion import cleaning
from restaurant_recs.models import Restaurant

log = logging.getLogger(__name__)

COST_COLUMN = "approx_cost(for two people)"
REQUIRED_COLUMNS = (
    "url",
    "address",
    "name",
    "online_order",
    "book_table",
    "rate",
    "votes",
    "phone",
    "location",
    "rest_type",
    "dish_liked",
    "cuisines",
    COST_COLUMN,
    "reviews_list",
    "menu_item",
    "listed_in(type)",
    "listed_in(city)",
)
EXPECTED_ROWS = 51_717
ROW_COUNT_TOLERANCE = 0.10
MAX_TOP_DISHES = 5


class SchemaError(ValueError):
    """The source data is missing columns the build needs."""


@dataclass
class BuildSummary:
    rows_in: int = 0
    rows_missing_name_or_location: int = 0
    duplicate_rows_merged: int = 0
    rows_invalid: int = 0
    restaurants_out: int = 0
    null_rating: int = 0
    null_cost: int = 0
    reviews_unparsed: int = 0
    names_repaired: int = 0
    budget_tiers: dict[str, int] = field(default_factory=dict)
    cost_percentiles: dict[str, float] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- load


def load_raw(settings: Settings) -> pd.DataFrame:
    """Download (or read from cache) the dataset and return it as a DataFrame."""
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    from datasets import load_dataset  # slow import; only needed here

    dataset = load_dataset(
        settings.dataset_name,
        split="train",
        revision=settings.dataset_revision,
        cache_dir=str(settings.hf_cache_dir) if settings.hf_cache_dir else None,
    )
    return dataset.to_pandas()


def check_schema(raw: pd.DataFrame, summary: BuildSummary) -> None:
    """Fail early with a clear list of missing columns (E1.04); warn on odd row counts (E1.05)."""
    missing = [column for column in REQUIRED_COLUMNS if column not in raw.columns]
    if missing:
        raise SchemaError(f"Source data is missing columns: {', '.join(missing)}")
    low, high = EXPECTED_ROWS * (1 - ROW_COUNT_TOLERANCE), EXPECTED_ROWS * (1 + ROW_COUNT_TOLERANCE)
    if not low <= len(raw) <= high:
        summary.warnings.append(
            f"Row count {len(raw):,} is far from the expected {EXPECTED_ROWS:,}; "
            "check that the right dataset revision was loaded."
        )


# ---------------------------------------------------------------------- transform


def clean_columns(raw: pd.DataFrame) -> pd.DataFrame:
    """Row-level cleaning; one output row per input row."""
    df = pd.DataFrame(
        {
            "name": raw["name"].map(cleaning.clean_text),
            "address": raw["address"].map(cleaning.clean_text),
            "location": raw["location"].map(cleaning.clean_text),
            "area": raw["listed_in(city)"].map(cleaning.clean_text),
            "listing_type": raw["listed_in(type)"].map(cleaning.clean_text),
            "rating": raw["rate"].map(cleaning.parse_rating),
            "votes": pd.to_numeric(raw["votes"], errors="coerce").fillna(0).clip(lower=0),
            "cost_for_two": raw[COST_COLUMN].map(cleaning.parse_cost),
            "cuisines": raw["cuisines"].map(cleaning.split_list).map(cleaning.normalise_cuisines),
            "rest_types": raw["rest_type"].map(cleaning.split_list),
            "online_order": raw["online_order"].map(cleaning.parse_yes_no),
            "book_table": raw["book_table"].map(cleaning.parse_yes_no),
            "dish_liked": raw["dish_liked"],
            "reviews_list": raw["reviews_list"],
            "raw_name": raw["name"],
        }
    )
    df["votes"] = df["votes"].astype(int)
    df["source_order"] = range(len(df))
    return df


def _sorted_unique(values: pd.Series) -> list[str]:
    return sorted({value for value in values.dropna() if value}, key=str.casefold)


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """One row per restaurant (E1.50-E1.56).

    Keeps the row with the most votes (ties: earliest in the source, E1.55) and merges the
    listing types and areas from every duplicate.
    """
    df = df.assign(
        key=[
            cleaning.dedup_key(name, address, location)
            for name, address, location in zip(
                df["name"], df["address"], df["location"], strict=True
            )
        ]
    )
    merged = df.groupby("key").agg(
        listing_types=("listing_type", _sorted_unique),
        areas=("area", _sorted_unique),
    )
    best = df.sort_values(
        ["key", "votes", "source_order"], ascending=[True, False, True], kind="mergesort"
    ).drop_duplicates("key", keep="first")
    return best.drop(columns=["listing_type", "area"]).join(merged, on="key")


def assign_ids(keys: pd.Series) -> pd.Series:
    """Short stable IDs; lengthen the hash if two restaurants would collide (E1.57)."""
    for length in (10, 12, 16, 40):
        ids = keys.map(lambda key, n=length: cleaning.make_restaurant_id(key, n))
        if ids.is_unique:
            return ids
    raise RuntimeError("Could not create unique restaurant IDs")  # unreachable in practice


def transform(raw: pd.DataFrame, settings: Settings) -> tuple[pd.DataFrame, BuildSummary]:
    """Turn the raw dataset into one validated row per restaurant."""
    summary = BuildSummary(rows_in=len(raw))
    check_schema(raw, summary)

    df = clean_columns(raw)

    usable = df["name"].notna() & df["location"].notna()  # E1.35
    summary.rows_missing_name_or_location = int((~usable).sum())
    df = df[usable]

    rows_before = len(df)
    df = deduplicate(df)
    summary.duplicate_rows_merged = rows_before - len(df)

    # Dishes and reviews are parsed after dedup: only for rows that are kept.
    df["top_dishes"] = df["dish_liked"].map(lambda v: cleaning.split_list(v)[:MAX_TOP_DISHES])
    df["review_snippets"] = df["reviews_list"].map(cleaning.parse_reviews)
    has_raw_reviews = df["reviews_list"].map(
        lambda v: not cleaning.is_missing(v) and str(v).strip() != "[]"
    )
    summary.reviews_unparsed = int((has_raw_reviews & (df["review_snippets"].map(len) == 0)).sum())
    summary.names_repaired = int(
        (df["name"] != df["raw_name"].map(cleaning.collapse_whitespace)).sum()
    )

    df["budget_tier"] = df["cost_for_two"].map(
        lambda cost: cleaning.budget_tier(
            None if pd.isna(cost) else int(cost),
            settings.budget_low_max,
            settings.budget_medium_max,
        )
    )
    df["restaurant_id"] = assign_ids(df["key"])

    restaurants, invalid = validate(df)
    summary.rows_invalid = invalid

    out = pd.DataFrame([r.model_dump() for r in restaurants])
    out = out.sort_values(
        ["location", "name"], key=lambda s: s.str.casefold(), kind="mergesort"
    ).reset_index(drop=True)
    out["cost_for_two"] = out["cost_for_two"].astype("Int64")

    summary.restaurants_out = len(out)
    summary.null_rating = int(out["rating"].isna().sum())
    summary.null_cost = int(out["cost_for_two"].isna().sum())
    summary.budget_tiers = {
        str(tier): int(count)
        for tier, count in out["budget_tier"].value_counts(dropna=False).items()
    }
    costs = out["cost_for_two"].dropna().astype(float)
    if len(costs):
        summary.cost_percentiles = {
            f"p{int(q * 100)}": float(costs.quantile(q)) for q in (0.2, 0.4, 0.5, 0.6, 0.8, 0.9)
        }
    return out, summary


def _none_if_nan(value):
    return None if pd.isna(value) else value


def validate(df: pd.DataFrame) -> tuple[list[Restaurant], int]:
    """Validate every row against Restaurant; log and skip failures (E1.60)."""
    restaurants: list[Restaurant] = []
    invalid = 0
    for row in df.itertuples(index=False):
        try:
            restaurants.append(
                Restaurant(
                    restaurant_id=row.restaurant_id,
                    name=row.name,
                    address=_none_if_nan(row.address),
                    location=row.location,
                    areas=row.areas,
                    cuisines=row.cuisines,
                    rating=_none_if_nan(row.rating),
                    votes=int(row.votes),
                    cost_for_two=None if pd.isna(row.cost_for_two) else int(row.cost_for_two),
                    budget_tier=_none_if_nan(row.budget_tier),
                    rest_types=row.rest_types,
                    listing_types=row.listing_types,
                    online_order=bool(row.online_order),
                    book_table=bool(row.book_table),
                    top_dishes=row.top_dishes,
                    review_snippets=row.review_snippets,
                )
            )
        except ValidationError as exc:
            invalid += 1
            log.warning("Skipping invalid row %r: %s", row.name, exc.errors()[0]["msg"])
    return restaurants, invalid


# ------------------------------------------------------------------------- output


def build_lookups(df: pd.DataFrame, settings: Settings, build_id: str) -> dict:
    """Dropdown lists and build metadata for the UI (E1.62, E1.63)."""
    locations = (
        df.groupby("location")
        .agg(restaurants=("restaurant_id", "size"), rated=("rating", "count"))
        .reset_index()
    )
    cuisines = df["cuisines"].explode().dropna().value_counts()
    return {
        "build_id": build_id,
        "dataset": {"name": settings.dataset_name, "revision": settings.dataset_revision},
        "restaurant_count": len(df),
        "budget_cutoffs": {
            "low_max": settings.budget_low_max,
            "medium_max": settings.budget_medium_max,
        },
        "locations": [
            {"name": r.location, "restaurants": int(r.restaurants), "rated": int(r.rated)}
            for r in sorted(locations.itertuples(), key=lambda r: r.location.casefold())
            if r.location
        ],
        "cuisines": [
            {"name": name, "restaurants": int(count)}
            for name, count in sorted(cuisines.items(), key=lambda item: item[0].casefold())
            if name
        ],
        "areas": sorted({a for areas in df["areas"] for a in areas if a}, key=str.casefold),
    }


def _replace_atomically(tmp: Path, final: Path) -> None:
    try:
        os.replace(tmp, final)
    except PermissionError as exc:
        raise PermissionError(
            f"Could not replace {final}: the file is locked. Close any program using it, "
            "pause OneDrive sync, or set DATA_DIR to a folder outside OneDrive."
        ) from exc


def write_outputs(df: pd.DataFrame, lookups: dict, settings: Settings) -> None:
    """Write both files via temp files so a crash never leaves a half-written file (E1.07)."""
    settings.processed_dir.mkdir(parents=True, exist_ok=True)

    parquet_tmp = settings.restaurants_path.with_suffix(".parquet.tmp")
    df.to_parquet(parquet_tmp, index=False)
    _replace_atomically(parquet_tmp, settings.restaurants_path)

    lookups_tmp = settings.lookups_path.with_suffix(".json.tmp")
    lookups_tmp.write_text(json.dumps(lookups, ensure_ascii=False, indent=2), encoding="utf-8")
    _replace_atomically(lookups_tmp, settings.lookups_path)


# --------------------------------------------------------------------------- main


def run(settings: Settings) -> BuildSummary:
    started = time.perf_counter()
    log.info("Loading %s (revision %s)...", settings.dataset_name, settings.dataset_revision)
    raw = load_raw(settings)
    log.info("Loaded %s rows; cleaning...", f"{len(raw):,}")
    df, summary = transform(raw, settings)
    build_id = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    write_outputs(df, build_lookups(df, settings, build_id), settings)
    log.info("Done in %.0fs", time.perf_counter() - started)
    return summary


def print_summary(summary: BuildSummary, settings: Settings) -> None:
    data = asdict(summary)
    warnings = data.pop("warnings")
    print("\nBuild summary")
    for key, value in data.items():
        print(f"  {key:32} {value}")
    print(f"  {'output':32} {settings.restaurants_path}")
    for warning in warnings:
        print(f"  WARNING: {warning}")


def main() -> int:
    # Windows consoles default to cp1252; restaurant names can contain other characters.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    logging.getLogger("httpx").setLevel(logging.WARNING)
    settings = get_settings()
    try:
        summary = run(settings)
    except SchemaError as exc:
        print(f"Build FAILED: {exc}", file=sys.stderr)
        return 1
    except (ConnectionError, OSError) as exc:
        print(
            f"Build FAILED: {exc}\nIf this is a download problem, check your network or proxy "
            "(HTTPS_PROXY) and run the build again: finished downloads are reused from the cache.",
            file=sys.stderr,
        )
        return 1
    print_summary(summary, settings)
    return 0


if __name__ == "__main__":
    sys.exit(main())
