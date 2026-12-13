"""Data models shared across the application."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

BudgetTier = Literal["low", "medium", "high"]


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
