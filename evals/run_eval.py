"""Run the scenario evaluation against the real Groq model.

Usage (from the project folder):
    python evals/run_eval.py --model openai/gpt-oss-120b --effort medium
    python evals/run_eval.py --model openai/gpt-oss-20b --effort low --only mg-road-buffet
    python evals/run_eval.py --report          # compare the saved runs

Results go to evals/results/<date>-<prompt>-<model>-<effort>.json, written after every
scenario. Groq's free tier limits tokens per minute and per day, so the runner paces
itself to --tpm tokens per minute, and stops cleanly when the daily limit is reached.
Run the same command again later and it carries on with the scenarios still missing
(use --fresh to start over).
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import deque
from dataclasses import asdict
from datetime import date
from pathlib import Path

from restaurant_recs.config import PROJECT_ROOT, Settings
from restaurant_recs.evaluation import load_scenarios, make_record, run_checks, summarise
from restaurant_recs.llm import GroqRanker, LLMResponse, LLMUnavailable
from restaurant_recs.prompting import UserMessage
from restaurant_recs.recommender import Recommender
from restaurant_recs.retrieval import get_retriever

EVALS_DIR = PROJECT_ROOT / "evals"
RESULTS_DIR = EVALS_DIR / "results"
DAILY_LIMIT_WORDS = ("per day", "tpd", "rpd")


class RecordingRanker(GroqRanker):
    """GroqRanker that keeps the last error message, to tell daily from per-minute limits."""

    last_error: str | None = None

    def rank(self, system_prompt: str, message: UserMessage) -> LLMResponse:
        self.last_error = None
        try:
            return super().rank(system_prompt, message)
        except LLMUnavailable as exc:
            self.last_error = str(exc)
            raise


class Pacer:
    """Waits before a request until the tokens used in the last minute leave room for it."""

    def __init__(self, tokens_per_minute: int) -> None:
        self.limit = tokens_per_minute
        self.history: deque[tuple[float, int]] = deque()
        self.estimate = 6500

    def wait(self) -> None:
        while True:
            now = time.monotonic()
            while self.history and now - self.history[0][0] > 60:
                self.history.popleft()
            used = sum(tokens for _, tokens in self.history)
            if used + self.estimate <= self.limit or not self.history:
                return
            time.sleep(max(1.0, 60 - (now - self.history[0][0]) + 0.5))

    def record(self, tokens: int | None) -> None:
        tokens = tokens or self.estimate
        self.history.append((time.monotonic(), tokens))
        self.estimate = round(0.7 * self.estimate + 0.3 * tokens)


def slug(text: str) -> str:
    return text.replace("/", "_").replace(" ", "_")


def find_unfinished(prompt: str, model: str, effort: str) -> Path | None:
    pattern = f"*-{prompt}-{slug(model)}-{effort}.json"
    for path in sorted(RESULTS_DIR.glob(pattern), reverse=True):
        if not json.loads(path.read_text(encoding="utf-8")).get("complete"):
            return path
    return None


def save(path: Path, data: dict) -> None:
    data["summary"] = summarise(data["scenarios"])
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def run(args: argparse.Namespace) -> int:
    settings = Settings(
        llm_model=args.model, llm_reasoning_effort=args.effort, prompt_version=args.prompt
    )
    scenarios = load_scenarios(Path(args.scenarios))
    if args.only:
        wanted = set(args.only.split(","))
        scenarios = [s for s in scenarios if s.id in wanted]

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    path = None if args.fresh else find_unfinished(args.prompt, args.model, args.effort)
    if path:
        data = json.loads(path.read_text(encoding="utf-8"))
        print(f"Resuming {path.name}: {len(data['scenarios'])} scenarios already done.")
    else:
        path = RESULTS_DIR / f"{date.today()}-{args.prompt}-{slug(args.model)}-{args.effort}.json"
        data = {
            "config": {
                "model": args.model,
                "reasoning_effort": args.effort,
                "prompt_version": args.prompt,
                "max_completion_tokens": settings.llm_max_completion_tokens,
                "prompt_char_budget": settings.prompt_char_budget,
                "scenarios_file": Path(args.scenarios).name,
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
            "complete": False,
            "scenarios": [],
        }
    done = {record["id"] for record in data["scenarios"]}

    retriever = get_retriever()
    ranker = RecordingRanker(settings)
    recommender = Recommender(retriever, ranker, settings)
    pacer = Pacer(args.tpm)

    for scenario in scenarios:
        if scenario.id in done:
            continue
        for attempt in range(3):
            pacer.wait()
            result = recommender.recommend(scenario.preferences)
            usage = result.usage
            pacer.record(
                (usage.prompt_tokens or 0) + (usage.completion_tokens or 0) if usage else None
            )
            error = ranker.last_error
            if result.fallback_reason != "rate_limit":
                break
            if error and any(word in error.casefold() for word in DAILY_LIMIT_WORDS):
                save(path, data)
                print(
                    f"\nDaily token limit reached. {len(data['scenarios'])} scenarios saved "
                    f"in {path.name}. Run the same command later to continue.\n{error}"
                )
                return 3
            print(f"  rate limited, waiting a minute (attempt {attempt + 1})")
            time.sleep(60)

        checks = run_checks(scenario, retriever.retrieve(scenario.preferences), result)
        record = make_record(scenario, checks, result, error)
        data["scenarios"].append(asdict(record))
        save(path, data)
        failed = [c.name for c in checks if c.passed is False]
        status = "PASS" if record.passed else "FAIL " + ", ".join(failed)
        tokens = f"{usage.prompt_tokens}/{usage.completion_tokens}" if usage else "-"
        print(f"{scenario.id:<36} {status:<40} {result.latency_ms:>6} ms  tokens {tokens}")

    all_ids = {s.id for s in load_scenarios(Path(args.scenarios))}
    data["complete"] = all_ids <= {record["id"] for record in data["scenarios"]}
    save(path, data)
    print_summary(path.name, data)
    return 0


def print_summary(name: str, data: dict) -> None:
    s = data["summary"]
    print(
        f"\n{name}: {s['passed']}/{s['scenarios']} scenarios passed "
        f"({s['pass_rate']:.0%}), fallbacks {s['fallbacks']}, "
        f"outside candidates {s['outside_candidates']}"
    )
    print(
        f"avg latency {s['avg_latency_ms']} ms, tokens in {s['avg_prompt_tokens']}, "
        f"out {s['avg_completion_tokens']} (reasoning {s['avg_reasoning_tokens']})"
    )
    for check, rate in s["check_pass_rates"].items():
        print(f"  {check:<22} {rate:.0%}")


def report() -> int:
    """Latest run per configuration, side by side."""
    latest: dict[tuple, tuple[Path, dict]] = {}
    for path in sorted(RESULTS_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        c = data["config"]
        latest[(c["prompt_version"], c["model"], c["reasoning_effort"])] = (path, data)
    if not latest:
        print("No results yet.")
        return 1
    checks = sorted(
        {k for _, d in latest.values() for k in d["summary"].get("check_pass_rates", {})}
    )
    header = (
        f"{'prompt / model / effort':<44}{'done':>6}{'pass':>7}"
        f"{'fallb':>7}{'ms':>7}{'in':>6}{'out':>6}"
    )
    print(header)
    for (prompt, model, effort), (_, d) in sorted(latest.items()):
        s = d["summary"]
        done = f"{s['scenarios']}" + ("" if d["complete"] else "*")
        print(
            f"{prompt + ' / ' + model + ' / ' + effort:<44}{done:>6}{s['pass_rate']:>7.0%}"
            f"{s['fallbacks']:>7}{s['avg_latency_ms'] or 0:>7}{s['avg_prompt_tokens'] or 0:>6}"
            f"{s['avg_completion_tokens'] or 0:>6}"
        )
        for check in checks:
            rate = s["check_pass_rates"].get(check)
            print(f"    {check:<22} {'-' if rate is None else f'{rate:.0%}'}")
    print("\n* = run not finished")
    return 0


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model", default="openai/gpt-oss-120b")
    parser.add_argument("--effort", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--prompt", default="system_v1", help="Prompt version (file in prompts/)")
    parser.add_argument("--scenarios", default=str(EVALS_DIR / "scenarios.yaml"))
    parser.add_argument("--only", help="Comma-separated scenario ids")
    parser.add_argument("--tpm", type=int, default=7500, help="Tokens per minute to stay under")
    parser.add_argument("--fresh", action="store_true", help="Start a new results file")
    parser.add_argument("--report", action="store_true", help="Compare saved runs and exit")
    args = parser.parse_args()
    return report() if args.report else run(args)


if __name__ == "__main__":
    raise SystemExit(main())
