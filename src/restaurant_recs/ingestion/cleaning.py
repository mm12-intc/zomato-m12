"""Small, pure functions that turn raw Zomato strings into clean values.

Every function accepts messy input (None, NaN, odd spacing) and never raises on bad data:
it returns None or an empty list instead. Edge-case IDs refer to Documents/edge-case.md.
"""

import ast
import hashlib
import math
import re
from typing import Any, Literal

BudgetTier = Literal["low", "medium", "high"]

_RATING_RE = re.compile(r"^\s*(\d+(?:\.\d+)?)\s*(?:/\s*5(?:\.0)?)?\s*$")
_NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?")
_WHITESPACE_RE = re.compile(r"\s+")
_RATED_PREFIX_RE = re.compile(r"^\s*RATED\s*", re.IGNORECASE)
# Characters that mis-decoded UTF-8 turns into: the Latin-1 range plus cp1252's extra
# symbols (the characters cp1252 puts at bytes 0x80-0x9f).
_CP1252_EXTRAS = "ŒœŠšŸŽžƒˆ˜–—‘-‚“-„†-•…‰‹›€™"
# Two or more in a row: a single accented letter (é in 'Crème') is left alone.
_SUSPECT_RUN_RE = re.compile(f"[\u0080-ÿ{_CP1252_EXTRAS}]{{2,}}")
_C1_CONTROL_RE = re.compile(r"[\x80-\x9f]")
# 'Ã' or 'Â' followed by a continuation-byte character: the signature of mojibake.
_UNREPAIRABLE_RE = re.compile(f"[ÃÂ][\u0080-¿{_CP1252_EXTRAS}]")
_MAX_REPAIR_PASSES = 10

# reviews_list strings above this size are skipped rather than parsed (E1.42).
MAX_REVIEWS_INPUT_CHARS = 2_000_000


def is_missing(value: Any) -> bool:
    """True for None, NaN and blank strings."""
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    return isinstance(value, str) and not value.strip()


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _repair_once(text: str) -> str | None:
    for encoding in ("cp1252", "latin-1"):
        try:
            return text.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return None


def _c1_to_cp1252(match: re.Match[str]) -> str:
    try:
        return bytes([ord(match.group(0))]).decode("cp1252")
    except UnicodeDecodeError:
        return ""


def _repair_run(match: re.Match[str]) -> str:
    original = run = match.group(0)
    for _ in range(_MAX_REPAIR_PASSES):
        repaired = _repair_once(run)
        if repaired is None or repaired == run:
            break
        run = repaired
    if run != original or not _UNREPAIRABLE_RE.search(run):
        return run
    # Damaged beyond decoding (seen in ~7% of review snippets). The run's last character
    # is usually the original cp1252 byte, e.g. '\x92' for an apostrophe: keep it if it's
    # readable, otherwise drop the junk.
    last = run[-1]
    if "\x80" <= last <= "\x9f":
        return _C1_CONTROL_RE.sub(_c1_to_cp1252, last)
    return ""


def fix_mojibake(text: str) -> str:
    """Repair UTF-8 text that was wrongly decoded as cp1252/Latin-1, possibly several times.

    The dataset has names like 'CafÃƒÂƒÃ‚Â©' (mis-decoded over and over) that should read
    'Café' (E1.36). Each run of suspicious characters is repaired on its own, one layer per
    pass, and a pass is kept only if it decodes cleanly, so correct text is never changed
    and one bad spot can't block the rest of a long review. Stray C1 control characters
    (e.g. '\\x92', a cp1252 apostrophe) are then mapped to their cp1252 meaning.
    """
    text = _SUSPECT_RUN_RE.sub(_repair_run, text)
    return _C1_CONTROL_RE.sub(_c1_to_cp1252, text)


def clean_text(value: Any) -> str | None:
    """Strip, collapse whitespace and repair encoding; None when empty."""
    if is_missing(value):
        return None
    text = collapse_whitespace(fix_mojibake(str(value)))
    return text or None


def normalise_key(value: Any) -> str:
    """Lower-case matching/dedup key: collapsed whitespace, no trailing punctuation (E1.53)."""
    text = clean_text(value) or ""
    return text.casefold().strip(" ,.;")


def parse_rating(value: Any) -> float | None:
    """'4.1/5' or '4.1 /5' -> 4.1; 'NEW', '-', blank or out of range -> None (E1.10-E1.17)."""
    if is_missing(value):
        return None
    if isinstance(value, int | float):
        number = float(value)
    else:
        match = _RATING_RE.match(str(value))
        if not match:
            return None
        number = float(match.group(1))
    if not 0 < number <= 5:
        return None
    return round(number, 1)


def parse_cost(value: Any) -> int | None:
    """'1,200' -> 1200, '₹300' or 'Rs. 300' -> 300.

    Blank, zero, negative or unparseable -> None (E1.20-E1.24).
    """
    if is_missing(value):
        return None
    if isinstance(value, int | float):
        number = float(value)
    else:
        text = str(value)
        match = _NUMBER_RE.search(text)
        if not match or text[: match.start()].rstrip().endswith("-"):
            return None
        number = float(match.group(0).replace(",", ""))
    if number <= 0:
        return None
    return int(round(number))


def split_list(value: Any) -> list[str]:
    """'Chinese, , Thai, chinese' -> ['Chinese', 'Thai'].

    Keeps the original spelling for display (no title-casing: E1.33) and removes empty
    items and case-insensitive duplicates, keeping the first spelling seen (E1.31, E1.32).
    """
    text = clean_text(value)
    if not text:
        return []
    items: list[str] = []
    seen: set[str] = set()
    for part in text.split(","):
        item = collapse_whitespace(part)
        key = item.casefold()
        if item and key not in seen:
            seen.add(key)
            items.append(item)
    return items


def parse_yes_no(value: Any) -> bool:
    """Case-insensitive 'yes' -> True; anything else, including blanks -> False (E1.37)."""
    return not is_missing(value) and str(value).strip().casefold() == "yes"


def truncate(text: str, max_chars: int) -> str:
    """Cut to max_chars at a word boundary where possible, adding '…' (E1.47)."""
    if len(text) <= max_chars:
        return text
    cut = text[: max_chars - 1]
    space = cut.rfind(" ")
    if space > max_chars // 2:
        cut = cut[:space]
    return cut.rstrip(" ,.;") + "…"


def parse_reviews(value: Any, max_reviews: int = 3, max_chars: int = 300) -> list[str]:
    """Turn the raw reviews_list string into up to max_reviews short snippets.

    Raw format: "[('Rated 4.0', 'RATED\\n  Great food...'), ...]". Each snippet keeps the
    reviewer's rating when present, e.g. "4.0/5: Great food...". Malformed or oversized
    input returns [] (E1.40-E1.43).
    """
    if is_missing(value):
        return []
    raw = str(value)
    if len(raw) > MAX_REVIEWS_INPUT_CHARS:
        return []
    try:
        parsed = ast.literal_eval(raw)
    except (ValueError, SyntaxError, MemoryError, RecursionError):
        return []
    if not isinstance(parsed, list | tuple):
        return []

    snippets: list[str] = []
    for item in parsed:
        if len(snippets) >= max_reviews:
            break
        if not isinstance(item, list | tuple) or len(item) != 2:
            continue
        rating_text, body = item
        body_text = clean_text(_RATED_PREFIX_RE.sub("", str(body)))
        if not body_text:
            continue
        rating = parse_rating(str(rating_text).replace("Rated", "")) if rating_text else None
        prefix = f"{rating}/5: " if rating is not None else ""
        snippets.append(truncate(prefix + body_text, max_chars))
    return snippets


def budget_tier(cost: int | None, low_max: int, medium_max: int) -> BudgetTier | None:
    """low <= low_max < medium <= medium_max < high; None when cost is unknown (E1.26)."""
    if cost is None:
        return None
    if cost <= low_max:
        return "low"
    if cost <= medium_max:
        return "medium"
    return "high"


# Spelling variants that refer to the same cuisine (E1.34). Keys are case-folded.
CUISINE_ALIASES = {"afghani": "Afghan"}


def normalise_cuisines(cuisines: list[str]) -> list[str]:
    """Apply CUISINE_ALIASES and drop duplicates created by the mapping."""
    result: list[str] = []
    seen: set[str] = set()
    for cuisine in cuisines:
        canonical = CUISINE_ALIASES.get(cuisine.casefold(), cuisine)
        if canonical.casefold() not in seen:
            seen.add(canonical.casefold())
            result.append(canonical)
    return result


def dedup_key(name: Any, address: Any, location: Any) -> str:
    """Identity of a restaurant: normalised name + address (E1.50-E1.53).

    Falls back to the location when the address is missing (E1.56).
    """
    place = normalise_key(address) or f"location:{normalise_key(location)}"
    return f"{normalise_key(name)}|{place}"


def make_restaurant_id(key: str, length: int = 10) -> str:
    """Stable short ID from a dedup key: the first `length` hex chars of its SHA-1."""
    return hashlib.sha1(key.encode("utf-8")).hexdigest()[:length]
