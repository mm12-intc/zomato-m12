"""Take the demo screenshots in docs/screenshots/ by driving the running app.

Covers the three demo cases from the implementation plan (Phase 6): a normal query, a
query where filters were loosened, and the no-AI fallback.

Needs: pip install -e ".[screenshots]" and Microsoft Edge (or Chrome: --browser chrome).
Start two copies of the app first (in two terminals): a normal one, and one that can't
reach Groq because it is pointed at a proxy that doesn't exist:

    streamlit run src/restaurant_recs/ui/app.py --server.port 8501
    $env:HTTPS_PROXY = "http://127.0.0.1:9"
    streamlit run src/restaurant_recs/ui/app.py --server.port 8502

then run:  python scripts/take_screenshots.py

Each AI query uses one Groq request, so the script waits between them to stay under the
free tier's tokens-per-minute limit.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass, field
from pathlib import Path

from playwright.sync_api import Page, sync_playwright

OUT = Path(__file__).resolve().parents[1] / "docs" / "screenshots"


@dataclass
class Query:
    file: str
    port: int
    location: str
    cuisines: list[str] = field(default_factory=list)
    budget: str | None = None  # label start: "Low", "Medium", "High"
    min_rating_steps: int = 0  # slider steps of 0.5 from the default 3.5
    extras: str = ""


QUERIES = [
    Query(
        "1-normal-query.png",
        8501,
        "Jayanagar",
        ["South Indian"],
        "Low",
        1,
        "breakfast with family",
    ),
    Query(
        "2-relaxed-filters.png",
        8501,
        "Indiranagar",
        ["Italian"],
        "Medium",
        1,
        "family-friendly, quick service",
    ),
    Query(
        "3-fallback-no-ai.png",
        8502,
        "Jayanagar",
        ["South Indian"],
        "Low",
        1,
        "breakfast with family",
    ),
]


def choose(page: Page, label: str, value: str) -> None:
    """Pick a value in a Streamlit selectbox or multiselect by typing it."""
    box = page.get_by_role("combobox", name=label)
    box.click()
    box.type(value)
    page.get_by_role("option", name=value, exact=True).first.click()


def ask(page: Page, base_url: str, q: Query) -> None:
    page.goto(f"{base_url}:{q.port}")
    page.get_by_text("What are you looking for?").wait_for(timeout=60_000)
    sidebar = page.locator('[data-testid="stSidebar"]')

    choose(page, "Location", q.location)
    chips = page.locator(".st-key-cuisine_pills")
    for cuisine in q.cuisines:
        chip = chips.get_by_role("button", name=cuisine, exact=True)
        if chip.count():  # popular cuisines are chips; the rest are in "More cuisines"
            chip.click()
        else:
            choose(page, "More cuisines", cuisine)
            page.keyboard.press("Escape")
    if q.budget:
        sidebar.get_by_text(q.budget, exact=False).first.click()
    if q.min_rating_steps:
        thumb = sidebar.get_by_role("slider").first  # minimum rating
        thumb.focus()
        key = "ArrowRight" if q.min_rating_steps > 0 else "ArrowLeft"
        for _ in range(abs(q.min_rating_steps)):
            thumb.press(key)
    if q.extras:
        page.get_by_role("textbox", name="Anything else?").fill(q.extras)

    sidebar.get_by_role("button", name="Get recommendations").click()
    page.get_by_text("How we picked these").wait_for(timeout=120_000)
    page.wait_for_timeout(1_000)  # let the last cards finish drawing


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://localhost")
    parser.add_argument("--browser", default="msedge", help="msedge or chrome")
    parser.add_argument("--pause", type=int, default=60, help="seconds between AI queries")
    args = parser.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel=args.browser)
        page = browser.new_page(viewport={"width": 1400, "height": 2000}, device_scale_factor=1)
        last_ai_query = 0.0
        for q in QUERIES:
            if q.port == 8501 and last_ai_query:
                time.sleep(max(0.0, args.pause - (time.monotonic() - last_ai_query)))
            ask(page, args.base_url, q)
            if q.port == 8501:
                last_ai_query = time.monotonic()
            page.screenshot(path=OUT / q.file, full_page=True)
            print("saved", OUT / q.file)
        browser.close()


if __name__ == "__main__":
    main()
