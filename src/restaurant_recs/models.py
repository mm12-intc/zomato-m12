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


# ---------------------------------------------------------------- LLM output (§5.6)
# Groq's strict mode needs every field required and no extra properties: a value that
# may be absent is "required but nullable", and extra="forbid" gives
# additionalProperties: false. Order in `picks` is the ranking, so there's no rank field.


class RankedPick(BaseModel):
    model_config = ConfigDict(extra="forbid")

    restaurant_id: str = Field(description="The candidate's id")
    explanation: str = Field(description="2-3 sentences on why it fits this user")
    caveats: str | None = Field(description="Anything the user should know, or null")


class LLMRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")

    picks: list[RankedPick] = Field(description="Best first")
    summary: str = Field(description="2-3 sentence overview of the choices")


# ---------------------------------------------------------------- results (§5.7)

PickSource = Literal["llm", "fallback"]
FallbackReason = Literal[
    "config",  # no key, bad key, no access: an operator must fix it
    "rate_limit",
    "connection",
    "api_error",
    "truncated",  # finish_reason was not "stop"
    "invalid_output",  # unparseable, or no usable picks
]


class Recommendation(BaseModel):
    rank: int = Field(ge=1)
    restaurant: Restaurant  # facts always come from the dataset, never from the LLM
    explanation: str
    caveats: str | None = None
    source: PickSource  # "fallback" = templated text, shown as "Also worth considering"


class LLMUsage(BaseModel):
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    reasoning_tokens: int | None = None


class RecommendationResult(BaseModel):
    recommendations: list[Recommendation]
    summary: str | None
    relaxations: list[str]
    candidate_count: int = Field(description="Restaurants that passed the filters")
    candidates_sent: int = Field(0, description="Candidates shown to the LLM")
    model: str | None = Field(description="Set only when the LLM's picks were used")
    prompt_version: str
    fallback_reason: FallbackReason | None = None
    dropped_ids: list[str] = Field(default_factory=list)
    mismatched_ids: list[str] = Field(
        default_factory=list,
        description="Picks dropped because their text was about another candidate",
    )
    usage: LLMUsage | None = None
    latency_ms: int
    cached: bool = Field(False, description="Reused from the response cache")

    @property
    def is_empty(self) -> bool:
        return not self.recommendations

    @property
    def used_fallback(self) -> bool:
        return self.fallback_reason is not None
