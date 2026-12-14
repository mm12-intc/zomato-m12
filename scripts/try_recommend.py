"""Manual end-to-end check: run recommend() for a few preference sets and print the result.

Usage:
    python scripts/try_recommend.py            # all three examples
    python scripts/try_recommend.py --only 2   # just the second
    python scripts/try_recommend.py --pause 0  # no wait between calls

Groq's free tier allows about 8,000 tokens per minute, so the script waits between
calls by default. To see the no-LLM fallback, point the client at a dead proxy:
    $env:HTTPS_PROXY = "http://127.0.0.1:9"; python scripts/try_recommend.py --only 1
"""

import argparse
import logging
import sys
import time

from restaurant_recs.models import RecommendationResult, UserPreferences
from restaurant_recs.recommender import recommend

EXAMPLES = [
    UserPreferences(
        location="Indiranagar",
        cuisines=["Italian"],
        budget="medium",
        min_rating=4.0,
        extras="family-friendly, quick service",
    ),
    UserPreferences(
        location="Koramangala 5th Block",
        cuisines=["North Indian", "Chinese"],
        budget="low",
        min_rating=3.5,
        extras="home delivery, good for a quick lunch",
        top_n=3,
    ),
    UserPreferences(
        location="Whitefield",
        cuisines=["Continental"],
        budget="high",
        min_rating=4.3,
        extras="good drinks for a group, no buffet",
    ),
]


def show(prefs: UserPreferences, result: RecommendationResult) -> None:
    print("=" * 78)
    print(prefs.model_dump(exclude={"top_n"}))
    if result.relaxations:
        print("Relaxed:", "; ".join(result.relaxations))
    if result.used_fallback:
        print(f"!! AI explanations unavailable ({result.fallback_reason}); templated text below")
    if result.is_empty:
        print("No restaurants found.")
        return
    if result.summary:
        print(f"\nSummary: {result.summary}\n")
    for rec in result.recommendations:
        r = rec.restaurant
        rating = f"{r.rating:.1f}" if r.rating is not None else "New"
        cost = f"₹{r.cost_for_two:,}" if r.cost_for_two else "?"
        label = "" if rec.source == "llm" else "  [Also worth considering]"
        print(
            f"{rec.rank}. {r.name} ({r.location}) | {rating} ({r.votes:,} votes) | {cost} "
            f"for two | {', '.join(r.cuisines)}{label}"
        )
        print(f"   {rec.explanation}")
        if rec.caveats:
            print(f"   Caveat: {rec.caveats}")
    usage = result.usage
    tokens = f"{usage.prompt_tokens} in / {usage.completion_tokens} out" if usage else "n/a"
    print(
        f"\nmodel={result.model} matched={result.candidate_count} "
        f"sent={result.candidates_sent} tokens={tokens} latency={result.latency_ms} ms "
        f"dropped={result.dropped_ids}"
    )


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", type=int, choices=range(1, len(EXAMPLES) + 1))
    parser.add_argument("--pause", type=float, default=45.0, help="Seconds between calls")
    args = parser.parse_args()

    chosen = [EXAMPLES[args.only - 1]] if args.only else EXAMPLES
    for i, prefs in enumerate(chosen):
        if i:
            time.sleep(args.pause)
        show(prefs, recommend(prefs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
