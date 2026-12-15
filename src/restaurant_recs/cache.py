"""In-memory cache of recommendation results (architecture §9, edge cases E6.01-E6.05).

The same question asked again within the TTL is answered without calling the LLM, which
saves time and Groq tokens. The key covers everything that changes the answer: the
normalised preferences, the prompt version, model, reasoning effort and data build.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable

from restaurant_recs.config import Settings
from restaurant_recs.models import RecommendationResult, UserPreferences


def _fold(text: str) -> str:
    return " ".join(text.split()).casefold()


def cache_key(prefs: UserPreferences, settings: Settings, data_version: str | None) -> str:
    """Same key for the same question, however it was typed (E6.01), and a new key when
    the prompt, model, effort or data changes (E6.02)."""
    payload = {
        "location": _fold(prefs.location),
        "budget": prefs.budget,
        "cuisines": sorted({_fold(c) for c in prefs.cuisines}),
        "min_rating": prefs.min_rating,
        "extras": _fold(prefs.extras),
        "top_n": prefs.top_n,
        "prompt": settings.prompt_version,
        "model": settings.llm_model,
        "effort": settings.llm_reasoning_effort,
        "data": data_version,
    }
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


class ResponseCache:
    """A small LRU with a time limit. Safe to share between Streamlit sessions."""

    def __init__(
        self,
        ttl_seconds: float,
        max_entries: int,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._clock = clock
        self._entries: OrderedDict[str, tuple[float, RecommendationResult]] = OrderedDict()
        self._lock = threading.Lock()

    @classmethod
    def from_settings(cls, settings: Settings) -> ResponseCache | None:
        """None when caching is switched off (CACHE_TTL_SECONDS=0)."""
        if settings.cache_ttl_seconds <= 0 or settings.cache_max_entries <= 0:
            return None
        return cls(settings.cache_ttl_seconds, settings.cache_max_entries)

    def get(self, key: str) -> RecommendationResult | None:
        with self._lock:
            entry = self._entries.get(key)
            if entry is None:
                return None
            stored_at, result = entry
            if self._clock() - stored_at >= self.ttl_seconds:  # expired: a normal miss (E6.05)
                del self._entries[key]
                return None
            self._entries.move_to_end(key)
            return result

    def put(self, key: str, result: RecommendationResult) -> None:
        """Only full answers are kept: a fallback or empty result is never cached, so the
        AI answer comes back as soon as the LLM recovers (E6.03)."""
        if result.used_fallback or result.is_empty:
            return
        with self._lock:
            self._entries[key] = (self._clock(), result)
            self._entries.move_to_end(key)
            while len(self._entries) > self.max_entries:  # size limit as well as TTL (E6.04)
                self._entries.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)
