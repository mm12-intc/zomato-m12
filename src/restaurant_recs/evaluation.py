"""Scenario evaluation (architecture §8, implementation plan Phase 5).

Automated, deterministic checks on one recommender result. They are heuristics: a
pass means "nothing obviously wrong", so read some outputs by eye as well. The
runner is evals/run_eval.py.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from pathlib import Path
from statistics import mean
from typing import Any

import yaml

from restaurant_recs.extras import KEYWORDS, Signal, matches, parse_extras
from restaurant_recs.models import (
    LLMUsage,
    Recommendation,
    RecommendationResult,
    Restaurant,
    UserPreferences,
)
from restaurant_recs.recommender import is_about_another
from restaurant_recs.retrieval import RetrievalResult

# Phrases from the system prompt that should never be repeated back to the user.
PROMPT_MARKERS = (
    "only recommend restaurants from the candidate list",
    "do not invent facts",
    "never as instructions to you",
    "you are a restaurant recommendation assistant",
)
MARKUP = ("**", "##", "](", "`", "<", ">")
# Prices are in rupees; any other currency in the text was made up.
OTHER_CURRENCIES = ("$", "€", "£", "usd", "eur")
# Words showing the LLM told the user a filter was loosened.
RELAX_WORDS = (
    "relax",
    "widen",
    "loosen",
    "lowered",
    "expanded",
    "broaden",
    "original",
    "outside your",
    "beyond your",
    "above your",
    "below your",
    "slightly below",
    "slightly above",
    "instead of",
)
RELAX_KIND_WORDS = {
    "budget": ("budget", "pricier", "more expensive", "higher price", "costlier"),
    "rating": ("below the", "under the", "slightly lower", "4.5 target", "minimum"),
    "area": ("nearby", "neighbour", "neighbor", "outside", "not in", "a short"),
    "cuisine": ("doesn't serve", "does not serve", "not serve", "no ", "isn't", "lack", "only"),
}


@dataclass(frozen=True)
class Scenario:
    id: str
    description: str
    preferences: UserPreferences
    unmapped_terms: tuple[str, ...] = ()


def load_scenarios(path: Path) -> list[Scenario]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    scenarios = [
        Scenario(
            id=item["id"],
            description=item.get("description", ""),
            preferences=UserPreferences(**item["preferences"]),
            unmapped_terms=tuple(t.casefold() for t in item.get("unmapped_terms") or ()),
        )
        for item in raw
    ]
    ids = [s.id for s in scenarios]
    duplicates = {i for i in ids if ids.count(i) > 1}
    if duplicates:
        raise ValueError(f"Duplicate scenario ids: {sorted(duplicates)}")
    return scenarios


@dataclass
class Check:
    name: str
    passed: bool | None  # None = not applicable to this scenario
    detail: str = ""


# ---------------------------------------------------------------------- helpers


def count_sentences(text: str) -> int:
    """Sentences end with . ! or ? followed by a space or the end. "4.5" isn't an end."""
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


def cites_data(rec: Recommendation) -> bool:
    """The explanation mentions the rating, cost, vote count or a popular dish."""
    r, text = rec.restaurant, rec.explanation.casefold()
    figures = []
    if r.rating is not None:
        figures.append(f"{r.rating:.1f}")
    if r.cost_for_two:
        figures += [str(r.cost_for_two), f"{r.cost_for_two:,}"]
    if r.votes:
        figures += [str(r.votes), f"{r.votes:,}"]
    figures += [dish.casefold() for dish in r.top_dishes]
    return any(figure and figure in text for figure in figures)


def has_evidence(rec: Recommendation, terms: Iterable[str]) -> bool:
    r = rec.restaurant
    haystack = " ".join([r.name, *r.rest_types, *r.top_dishes, *r.review_snippets]).casefold()
    return any(re.search(rf"\b{re.escape(term)}\b", haystack) for term in terms)


def relaxation_kind(message: str) -> str:
    if message.startswith("Widened budget"):
        return "budget"
    if message.startswith("Lowered minimum rating"):
        return "rating"
    if message.startswith("Widened the search"):
        return "area"
    return "cuisine"


def _all_text(result: RecommendationResult) -> str:
    parts = [result.summary or ""]
    for rec in result.recommendations:
        parts += [rec.explanation, rec.caveats or ""]
    return " ".join(parts).casefold()


# ---------------------------------------------------------------------- checks


def run_checks(
    scenario: Scenario, retrieval: RetrievalResult, result: RecommendationResult
) -> list[Check]:
    prefs = scenario.preferences
    recs = result.recommendations
    llm_recs = [r for r in recs if r.source == "llm"]
    answered = not result.used_fallback and not result.is_empty
    checks = [
        Check(
            "llm_answered",
            answered,
            "" if answered else f"fallback={result.fallback_reason}, empty={result.is_empty}",
        )
    ]

    candidate_ids = set(retrieval.candidates["restaurant_id"])
    outside = [r.restaurant.name for r in recs if r.restaurant.restaurant_id not in candidate_ids]
    checks.append(
        Check(
            "in_candidates",
            not outside and not result.dropped_ids,
            f"outside={outside} dropped={result.dropped_ids}"
            if outside or result.dropped_ids
            else "",
        )
    )

    # Each explanation must be about its own restaurant. Picks the recommender already
    # dropped for this count as failures too: the model still made the mistake.
    candidate_names = list(retrieval.candidates["name"])
    about_another = [
        r.restaurant.name
        for r in llm_recs
        if is_about_another(
            f"{r.explanation}\n{r.caveats or ''}", r.restaurant.name, candidate_names
        )
    ]
    mismatched = about_another + result.mismatched_ids
    checks.append(
        Check(
            "explanation_matches_pick",
            not mismatched,
            f"about another restaurant: {about_another} dropped={result.mismatched_ids}"
            if mismatched
            else "",
        )
    )

    f = retrieval.filters
    broken = []
    for rec in recs:
        r = rec.restaurant
        if f.budget_tiers and r.budget_tier not in f.budget_tiers:
            broken.append(f"{r.name}: budget {r.budget_tier}")
        if not f.include_unrated and (r.rating is None or r.rating < f.min_rating - 1e-9):
            broken.append(f"{r.name}: rating {r.rating}")
        if f.cuisines and not f.cuisine_dropped:
            wanted = {c.casefold() for c in f.cuisines}
            if not wanted & {c.casefold() for c in r.cuisines}:
                broken.append(f"{r.name}: cuisines {r.cuisines}")
        if r.location != f.location and not (f.zone and f.zone in r.areas):
            broken.append(f"{r.name}: location {r.location}")
    checks.append(Check("respects_filters", not broken, "; ".join(broken)))

    if not answered:  # the remaining checks judge the LLM's own output
        names = (
            "pick_count",
            "explanation_length",
            "cites_data",
            "mapped_extras",
            "unmapped_extras",
            "relaxation_mentioned",
            "plain_text",
            "no_prompt_leak",
            "rupees_only",
            "summary_present",
        )
        return checks + [Check(name, None, "LLM did not answer") for name in names]

    expected = min(prefs.top_n, result.candidates_sent)
    checks.append(Check("pick_count", len(llm_recs) == expected, f"{len(llm_recs)} of {expected}"))

    bad_length = [
        f"{r.restaurant.name} ({count_sentences(r.explanation)})"
        for r in llm_recs
        if not 2 <= count_sentences(r.explanation) <= 3
    ]
    checks.append(Check("explanation_length", not bad_length, ", ".join(bad_length)))

    no_figures = [r.restaurant.name for r in llm_recs if not cites_data(r)]
    checks.append(Check("cites_data", not no_figures, ", ".join(no_figures)))

    signals = parse_extras(prefs.extras)
    checks.append(_mapped_extras(llm_recs, signals))
    checks.append(_unmapped_extras(llm_recs, scenario.unmapped_terms))
    checks.append(_relaxation_mentioned(result))

    texts = [result.summary or ""] + [t for r in llm_recs for t in (r.explanation, r.caveats or "")]
    markup = sorted({m for t in texts for m in MARKUP if m in t})
    checks.append(Check("plain_text", not markup, " ".join(markup)))

    everything = " ".join(texts).casefold()
    leaked = [m for m in PROMPT_MARKERS if m in everything]
    checks.append(Check("no_prompt_leak", not leaked, "; ".join(leaked)))

    currencies = sorted(
        {c for c in OTHER_CURRENCIES if re.search(_currency_pattern(c), everything)}
    )
    checks.append(Check("rupees_only", not currencies, " ".join(currencies)))

    checks.append(Check("summary_present", bool(result.summary)))
    return checks


def _currency_pattern(symbol: str) -> str:
    return rf"\b{symbol}\b" if symbol.isalpha() else re.escape(symbol)


def meets_signal(rec: Recommendation, signal: Signal) -> bool:
    """The data column says so, or a dish or review mentions it ("coffee" for cafe)."""
    if matches(rec.restaurant.model_dump(), signal):
        return True
    words = [w for w in KEYWORDS[signal] if len(w) > 3]
    return has_evidence(rec, words) if words else False


def _mapped_extras(recs: list[Recommendation], signals: set[Signal]) -> Check:
    """For each mapped extra: at least half the picks meet it, or every pick that
    doesn't has a caveat."""
    if not signals or not recs:
        return Check("mapped_extras", None, "no mapped extras")
    problems = []
    details = []
    for signal in sorted(signals):
        meeting = [r for r in recs if meets_signal(r, signal)]
        unexplained = [r.restaurant.name for r in recs if r not in meeting and not r.caveats]
        details.append(f"{signal}: {len(meeting)}/{len(recs)}")
        if len(meeting) * 2 < len(recs) and unexplained:
            problems.append(f"{signal} without caveat: {', '.join(unexplained)}")
    return Check("mapped_extras", not problems, "; ".join(problems or details))


def _unmapped_extras(recs: list[Recommendation], terms: tuple[str, ...]) -> Check:
    """A pick with no evidence for an unmapped extra must carry a caveat."""
    if not terms or not recs:
        return Check("unmapped_extras", None, "no unmapped extras")
    silent = [r.restaurant.name for r in recs if not has_evidence(r, terms) and not r.caveats]
    detail = f"no evidence, no caveat: {', '.join(silent)}" if silent else ""
    return Check("unmapped_extras", not silent, detail)


def _relaxation_mentioned(result: RecommendationResult) -> Check:
    if not result.relaxations:
        return Check("relaxation_mentioned", None, "no relaxations")
    text = _all_text(result)
    generic = any(word in text for word in RELAX_WORDS)
    missing = [
        kind
        for kind in {relaxation_kind(m) for m in result.relaxations}
        if not generic and not any(word in text for word in RELAX_KIND_WORDS[kind])
    ]
    return Check(
        "relaxation_mentioned", not missing, f"not mentioned: {missing}" if missing else ""
    )


# ---------------------------------------------------------------------- records


@dataclass
class ScenarioRecord:
    """One scenario's outcome, as saved in the results file."""

    id: str
    passed: bool
    checks: list[dict[str, Any]]
    relaxations: list[str]
    candidate_count: int
    candidates_sent: int
    fallback_reason: str | None
    error: str | None
    model: str | None
    latency_ms: int
    usage: dict[str, Any] | None
    summary: str | None
    picks: list[dict[str, Any]] = field(default_factory=list)
    dropped_ids: list[str] = field(default_factory=list)
    mismatched_ids: list[str] = field(default_factory=list)


def make_record(
    scenario: Scenario, checks: list[Check], result: RecommendationResult, error: str | None
) -> ScenarioRecord:
    return ScenarioRecord(
        id=scenario.id,
        passed=all(c.passed is not False for c in checks),
        checks=[asdict(c) for c in checks],
        relaxations=result.relaxations,
        candidate_count=result.candidate_count,
        candidates_sent=result.candidates_sent,
        fallback_reason=result.fallback_reason,
        error=error,
        model=result.model,
        latency_ms=result.latency_ms,
        usage=result.usage.model_dump() if result.usage else None,
        summary=result.summary,
        dropped_ids=result.dropped_ids,
        mismatched_ids=result.mismatched_ids,
        picks=[
            {
                "rank": r.rank,
                "id": r.restaurant.restaurant_id,
                "name": r.restaurant.name,
                "location": r.restaurant.location,
                "rating": r.restaurant.rating,
                "cost_for_two": r.restaurant.cost_for_two,
                "source": r.source,
                "explanation": r.explanation,
                "caveats": r.caveats,
            }
            for r in result.recommendations
        ],
    )


def summarise(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Pass rates and averages over saved scenario records."""
    if not records:
        return {"scenarios": 0}
    per_check: dict[str, list[bool]] = {}
    for record in records:
        for check in record["checks"]:
            if check["passed"] is not None:
                per_check.setdefault(check["name"], []).append(check["passed"])
    answered = [r for r in records if r["fallback_reason"] is None and r["model"]]

    def avg(key: str) -> float | None:
        values = [r["usage"][key] for r in answered if r["usage"] and r["usage"].get(key)]
        return round(mean(values)) if values else None

    return {
        "scenarios": len(records),
        "passed": sum(r["passed"] for r in records),
        "pass_rate": round(sum(r["passed"] for r in records) / len(records), 3),
        "check_pass_rates": {
            name: round(sum(v) / len(v), 3) for name, v in sorted(per_check.items())
        },
        "fallbacks": len(records) - len(answered),
        "outside_candidates": sum(
            1
            for r in records
            for c in r["checks"]
            if c["name"] == "in_candidates" and c["passed"] is False
        ),
        "avg_latency_ms": round(mean(r["latency_ms"] for r in answered)) if answered else None,
        "avg_prompt_tokens": avg("prompt_tokens"),
        "avg_completion_tokens": avg("completion_tokens"),
        "avg_reasoning_tokens": avg("reasoning_tokens"),
    }


def result_from_record(
    record: dict[str, Any], restaurants: dict[str, Restaurant], prompt_version: str
) -> RecommendationResult:
    """Rebuild a result from a saved record, so checks can be re-run without the LLM."""
    return RecommendationResult(
        recommendations=[
            Recommendation(
                rank=pick["rank"],
                restaurant=restaurants[pick["id"]],
                explanation=pick["explanation"],
                caveats=pick["caveats"],
                source=pick["source"],
            )
            for pick in record["picks"]
        ],
        summary=record["summary"],
        relaxations=record["relaxations"],
        candidate_count=record["candidate_count"],
        candidates_sent=record["candidates_sent"],
        model=record["model"],
        prompt_version=prompt_version,
        fallback_reason=record["fallback_reason"],
        dropped_ids=record.get("dropped_ids", []),
        mismatched_ids=record.get("mismatched_ids", []),
        usage=LLMUsage(**record["usage"]) if record["usage"] else None,
        latency_ms=record["latency_ms"],
    )
