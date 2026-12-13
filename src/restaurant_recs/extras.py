"""Turn the user's free-text extras into structured signals (architecture §5.3).

Only phrases that map cleanly to a data column become signals. Everything else
("family-friendly", "romantic") is left to the LLM, which sees the full text anyway.
Signals are soft: they raise a restaurant's pre-score but never filter anything out.
"""

import re
import unicodedata
from collections.abc import Callable, Iterable, Mapping
from enum import StrEnum
from typing import Any


class Signal(StrEnum):
    QUICK_SERVICE = "quick service"
    DELIVERY = "delivery"
    TABLE_BOOKING = "table booking"
    BUFFET = "buffet"
    DRINKS = "drinks"
    CAFE = "cafe"
    DESSERT = "dessert"


# Phrases are matched as whole words, after lower-casing and removing accents (E2.41, E2.43).
KEYWORDS: dict[Signal, tuple[str, ...]] = {
    Signal.QUICK_SERVICE: ("quick service", "fast service", "quick", "quickly", "fast", "speedy"),
    Signal.DELIVERY: (
        "home delivery",
        "order online",
        "online order",
        "online ordering",
        "delivery",
        "deliver",
        "delivers",
    ),
    Signal.TABLE_BOOKING: (
        "book a table",
        "table booking",
        "book",
        "booking",
        "reservation",
        "reservations",
        "reserve",
        "table",
    ),
    Signal.BUFFET: ("buffet", "buffets"),
    Signal.DRINKS: (
        "bar",
        "bars",
        "drink",
        "drinks",
        "pub",
        "pubs",
        "nightlife",
        "beer",
        "brewery",
        "microbrewery",
        "cocktail",
        "cocktails",
        "lounge",
    ),
    Signal.CAFE: ("cafe", "cafes", "coffee"),
    Signal.DESSERT: ("dessert", "desserts", "sweet", "sweets"),
}

# A keyword preceded by one of these, within three words in the same clause, is negated:
# "no buffet", "no bar or pub" (E2.42). Clauses end at punctuation or "but", so in
# "no buffet, quick service" the "no" doesn't reach "quick".
NEGATIONS = frozenset({"no", "not", "avoid", "without", "dont", "never", "except", "skip"})
_NEGATION_WINDOW = 3

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_CLAUSE_SPLIT_RE = re.compile(r"[,.;:!?\n/()]+|\bbut\b", re.IGNORECASE)


def _tokens(text: str) -> list[str]:
    """Lower-case words with accents removed; apostrophes dropped so "don't" -> "dont"."""
    decomposed = unicodedata.normalize("NFKD", text)
    plain = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    plain = plain.casefold().replace("'", "").replace("’", "")
    return _TOKEN_RE.findall(plain)


def _occurrences(tokens: list[str], phrase: list[str]) -> Iterable[int]:
    size = len(phrase)
    for start in range(len(tokens) - size + 1):
        if tokens[start : start + size] == phrase:
            yield start


def _is_negated(tokens: list[str], start: int) -> bool:
    window = tokens[max(0, start - _NEGATION_WINDOW) : start]
    return any(token in NEGATIONS for token in window)


def _mentioned(clauses: list[list[str]], phrase: list[str]) -> bool:
    return any(
        not _is_negated(tokens, start)
        for tokens in clauses
        for start in _occurrences(tokens, phrase)
    )


def parse_extras(text: str) -> set[Signal]:
    """Signals the user asked for. A signal counts if any phrase for it appears un-negated."""
    clauses = [_tokens(part) for part in _CLAUSE_SPLIT_RE.split(text or "")]
    return {
        signal
        for signal, phrases in KEYWORDS.items()
        if any(_mentioned(clauses, phrase.split()) for phrase in phrases)
    }


# ------------------------------------------------------------------ matching rows


def _has_any(values: Iterable[str], targets: set[str]) -> bool:
    return any(str(value).casefold() in targets for value in values)


PREDICATES: dict[Signal, Callable[[Mapping[str, Any]], bool]] = {
    Signal.QUICK_SERVICE: lambda r: _has_any(r["rest_types"], {"quick bites", "food court"}),
    Signal.DELIVERY: lambda r: bool(r["online_order"]),
    Signal.TABLE_BOOKING: lambda r: bool(r["book_table"]),
    Signal.BUFFET: lambda r: _has_any(r["listing_types"], {"buffet"}),
    Signal.DRINKS: lambda r: (
        _has_any(r["listing_types"], {"drinks & nightlife", "pubs and bars"})
        or _has_any(r["rest_types"], {"bar", "pub", "lounge", "microbrewery", "club"})
    ),
    Signal.CAFE: lambda r: (
        _has_any(r["rest_types"], {"cafe"}) or _has_any(r["cuisines"], {"cafe", "coffee"})
    ),
    Signal.DESSERT: lambda r: (
        _has_any(r["listing_types"], {"desserts"})
        or _has_any(r["rest_types"], {"dessert parlor", "sweet shop"})
    ),
}


def matches(restaurant: Mapping[str, Any], signal: Signal) -> bool:
    return PREDICATES[signal](restaurant)


def match_ratio(restaurant: Mapping[str, Any], signals: Iterable[Signal]) -> float:
    """Share of the requested signals this restaurant satisfies; 0.0 when none requested."""
    signals = list(signals)
    if not signals:
        return 0.0
    return sum(matches(restaurant, signal) for signal in signals) / len(signals)
