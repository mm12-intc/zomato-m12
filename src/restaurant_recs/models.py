"""Data models shared across the application."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

BudgetTier = Literal["low", "medium", "high"]

MAX_EXTRAS_CHARS = 500


class Restaurant(BaseModel):
    """One unique restaurant after cleaning and deduplication (architecture §5.1)."""

    model_config = ConfigDict(frozen=True)

    restaurant_id: str = Field(min_length=10, max_length=40)
    name: str = Field(min_length=1)
    address: str | None
    location: str = Field(min_length=1, description="Neighbourhood, e.g. 'Indiranagar'")
    areas: list[str] = Field(
        description="Zomato browsing zones (listed_in(city)) the restaurant appears under"
    )
    cuisines: list[str]
    rating: float | None = Field(None, gt=0, le=5)
    votes: int = Field(ge=0)
    cost_for_two: int | None = Field(None, gt=0, description="Approximate cost for two, INR")
    budget_tier: BudgetTier | None
    rest_types: list[str]
    listing_types: list[str] = Field(description="Buffet, Cafes, Delivery, Dine-out, ...")
    online_order: bool
    book_table: bool
    top_dishes: list[str]
    review_snippets: list[str]


class UserPreferences(BaseModel):
    """What the user asked for (architecture §5.3).

    Shape checks happen here. Checking location and cuisines against the data, and
    fixing their spelling, happens in the retriever, which knows the data.
    """

    model_config = ConfigDict(str_strip_whitespace=True)

    location: str = Field(min_length=1, description="A Bangalore neighbourhood")
    budget: BudgetTier | None = None
    cuisines: list[str] = Field(default_factory=list, description="Any-of; empty = no limit")
    min_rating: float = Field(0.0, ge=0, le=5)
    extras: str = Field("", description="Free text, e.g. 'family-friendly, quick service'")
    top_n: int = Field(5, ge=1, le=10)

    @field_validator("cuisines")
    @classmethod
    def _dedupe_cuisines(cls, value: list[str]) -> list[str]:
        # Drop blanks and case-insensitive duplicates, keep first spelling (E2.06).
        seen: set[str] = set()
        result: list[str] = []
        for cuisine in value:
            cuisine = " ".join(cuisine.split())
            if cuisine and cuisine.casefold() not in seen:
                seen.add(cuisine.casefold())
                result.append(cuisine)
        return result

    @field_validator("extras")
    @classmethod
    def _cap_extras(cls, value: str) -> str:
        # Long pastes are cut, not rejected (E2.08).
        return " ".join(value.split())[:MAX_EXTRAS_CHARS]

    @field_validator("min_rating")
    @classmethod
    def _round_rating(cls, value: float) -> float:
        return round(value, 1)
