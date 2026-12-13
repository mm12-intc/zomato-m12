"""Pipeline tests on tests/fixtures/sample_rows.csv (20 raw rows, one per edge case)."""

import json
from pathlib import Path

import pandas as pd
import pytest

from restaurant_recs import repository
from restaurant_recs.config import Settings
from restaurant_recs.ingestion import build

FIXTURE = Path(__file__).parent / "fixtures" / "sample_rows.csv"


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return pd.read_csv(FIXTURE, dtype=str, encoding="utf-8")


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings(_env_file=None)


@pytest.fixture(scope="module")
def result(raw, settings):
    return build.transform(raw, settings)


@pytest.fixture(scope="module")
def out(result) -> pd.DataFrame:
    return result[0]


@pytest.fixture(scope="module")
def summary(result) -> build.BuildSummary:
    return result[1]


def one(out: pd.DataFrame, name: str, location: str | None = None) -> pd.Series:
    rows = out[out["name"] == name]
    if location:
        rows = rows[rows["location"] == location]
    assert len(rows) == 1, f"expected exactly one {name!r}, got {len(rows)}"
    return rows.iloc[0]


# ------------------------------------------------------------------------ summary


def test_summary_counts(summary):
    assert summary.rows_in == 20
    assert summary.rows_missing_name_or_location == 2  # E1.35
    assert summary.duplicate_rows_merged == 3
    assert summary.restaurants_out == 15
    assert summary.rows_invalid == 0
    assert summary.null_rating == 3
    assert summary.null_cost == 2
    assert summary.reviews_unparsed == 1  # E1.41
    assert summary.names_repaired == 1  # E1.36


def test_small_input_triggers_row_count_warning(summary):
    assert any("Row count" in warning for warning in summary.warnings)  # E1.05


def test_missing_column_fails_early(raw, settings):
    with pytest.raises(build.SchemaError, match="rate"):  # E1.04
        build.transform(raw.drop(columns=["rate"]), settings)


# -------------------------------------------------------------------------- dedup


def test_duplicate_listings_merge_into_one(out):
    spice = one(out, "Spice Garden", "Banashankari")
    assert spice["listing_types"] == ["Buffet", "Delivery", "Dine-out"]  # E1.50
    assert spice["areas"] == ["Banashankari", "Jayanagar"]


def test_dedup_keeps_most_votes_then_earliest_row(out):
    spice = one(out, "Spice Garden", "Banashankari")
    assert spice["votes"] == 120
    assert spice["rating"] == 4.2  # row 2 wins the tie with row 3 (E1.54, E1.55)


def test_chain_branch_and_food_court_stay_separate(out):
    assert len(out[out["name"] == "Spice Garden"]) == 2  # E1.51
    assert one(out, "Roll Corner")["location"] == "Banashankari"  # E1.52


def test_missing_address_dedups_on_location(out):
    chai = one(out, "Chai Stop")  # E1.56
    assert pd.isna(chai["address"])
    assert chai["listing_types"] == ["Delivery", "Dine-out"]
    assert chai["votes"] == 12


# ---------------------------------------------------------------------- cleaning


def test_values_cleaned(out):
    dragon = one(out, "Dragon Bowl")
    assert pd.isna(dragon["rating"])  # NEW
    assert dragon["cost_for_two"] == 1200
    assert dragon["budget_tier"] == "high"
    assert dragon["cuisines"] == ["Chinese", "Thai"]
    assert dragon["rest_types"] == ["Casual Dining", "Bar"]
    assert dragon["book_table"]


def test_missing_cost_kept_without_tier(out):
    for name in ("Mystery Mess", "Free Lunch"):  # E1.22, E1.23
        row = one(out, name)
        assert pd.isna(row["cost_for_two"])
        assert pd.isna(row["budget_tier"])


def test_names_repaired_and_capitalisation_kept(out):
    assert one(out, "Café Coffee Spot")["budget_tier"] == "medium"
    shack = one(out, "McDonald's BBQ Shack")  # E1.33
    assert shack["cuisines"] == ["BBQ", "Burger"]
    assert shack["cost_for_two"] == 300


def test_other_edge_values(out):
    assert one(out, "Kabul Kitchen")["cuisines"] == ["Afghan", "Kebab"]
    assert one(out, "Quiet Corner")["votes"] == 0
    assert pd.isna(one(out, "Too Good To Be True")["rating"])
    assert one(out, "Boundary Bistro")["budget_tier"] == "medium"
    dosa = one(out, "Dosa Point")
    assert dosa["online_order"] and not dosa["book_table"]


def test_dishes_and_reviews(out):
    spice = one(out, "Spice Garden", "Banashankari")
    assert spice["top_dishes"] == ["Biryani", "Paneer Tikka", "Dal Makhani", "Naan", "Raita"]
    assert len(spice["review_snippets"]) == 3
    assert spice["review_snippets"][0].startswith("4.0/5: Great food")
    assert one(out, "Broken Reviews Diner")["review_snippets"] == []


def test_ids_unique_and_stable(raw, settings, out):
    assert out["restaurant_id"].is_unique
    again, _ = build.transform(raw, settings)
    assert list(again["restaurant_id"]) == list(out["restaurant_id"])  # E1.06


# ------------------------------------------------------------------------ outputs


@pytest.fixture()
def written(tmp_path, out):
    settings = Settings(_env_file=None, data_dir=tmp_path)
    lookups = build.build_lookups(out, settings, build_id="test-build")
    build.write_outputs(out, lookups, settings)
    repository.clear_cache()
    yield settings
    repository.clear_cache()


def test_outputs_written_without_temp_files(written):
    assert written.restaurants_path.exists()
    assert written.lookups_path.exists()
    assert not list(written.processed_dir.glob("*.tmp"))  # E1.07


def test_parquet_round_trip_keeps_lists_and_nulls(written):
    df = repository.load_restaurants(written.restaurants_path)
    assert len(df) == 15
    spice = df[(df["name"] == "Spice Garden") & (df["location"] == "Banashankari")].iloc[0]
    assert isinstance(spice["cuisines"], list)  # E1.61
    assert isinstance(spice["review_snippets"], list)

    mess = repository.to_restaurant(df[df["name"] == "Mystery Mess"].iloc[0])
    assert mess.rating is None
    assert mess.cost_for_two is None
    assert mess.budget_tier is None
    assert repository.to_restaurant(spice).areas == ["Banashankari", "Jayanagar"]


def test_lookups_sorted_and_clean(written):
    lookups = json.loads(written.lookups_path.read_text(encoding="utf-8"))
    assert lookups["build_id"] == "test-build"
    assert lookups["restaurant_count"] == 15
    assert lookups["budget_cutoffs"] == {"low_max": 300, "medium_max": 600}

    locations = repository.get_locations(written.lookups_path)
    assert locations == sorted(locations, key=str.casefold)
    assert "" not in locations  # E1.62
    cuisines = repository.get_cuisines(written.lookups_path)
    assert cuisines == sorted(cuisines, key=str.casefold)
    assert "Afghani" not in cuisines

    hsr = next(item for item in lookups["locations"] if item["name"] == "HSR")
    assert hsr == {"name": "HSR", "restaurants": 2, "rated": 1}  # E1.63 data


def test_missing_data_gives_clear_error(tmp_path):
    repository.clear_cache()
    with pytest.raises(repository.DataNotBuiltError, match="ingestion.build"):  # E4.30
        repository.load_restaurants(tmp_path / "restaurants.parquet")
