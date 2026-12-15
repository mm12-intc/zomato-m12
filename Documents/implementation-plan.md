# Implementation Plan: AI-Powered Restaurant Recommendation System

This plan turns [architecture.md](architecture.md) into a build order. It meets the requirements in [ProblemStatement.md](ProblemStatement.md). Each phase ends with something you can run and check before moving on.

---

## Overview

| Phase | Name | Outcome | Depends on | Rough size |
|---|---|---|---|---|
| 0 | Project setup | Repo, environment, config and credentials ready | — | 0.5 day |
| 1 | Data ingestion | Clean `restaurants.parquet` + `lookups.json` | 0 | 1–1.5 days |
| 2 | Candidate retrieval | Filters, relaxation and pre-scoring return ≤ 20 candidates | 1 | 1 day |
| 3 | LLM recommendation engine | Prompt → Groq LLM → validated, ranked recommendations | 2 | 1.5 days |
| 4 | User interface | Streamlit form and recommendation cards | 3 | 1 day |
| 5 | Evaluation and tuning | Scenario evals; model, reasoning effort and prompt chosen | 4 | 1 day |
| 6 | Polish and hand-off | README, caching, logging, demo | 5 | 0.5–1 day |

Total: about 6.5–7.5 working days for one person. The sizes are planning estimates, not measurements.

```mermaid
flowchart LR
    P0[0. Setup] --> P1[1. Data]
    P1 --> P2[2. Retrieval]
    P2 --> P3[3. LLM engine]
    P3 --> P4[4. UI]
    P4 --> P5[5. Evaluation]
    P5 --> P6[6. Polish]
```

### Requirement Traceability

| Problem statement requirement | Built in phase |
|---|---|
| Load and preprocess the Zomato dataset from Hugging Face | 1 |
| Extract name, location, cuisine, cost, rating | 1 |
| Collect location, budget, cuisine, minimum rating, extra preferences | 2 (model), 4 (UI) |
| Filter and prepare relevant restaurant data | 2 |
| Pass structured results into an LLM prompt; design the prompt | 3 |
| LLM ranks restaurants, explains each, optionally summarises | 3 |
| Display name, cuisine, rating, estimated cost, AI explanation | 4 |

---

## Phase 0: Project Setup

**Goal:** an empty but runnable project with tooling, config and LLM access confirmed.

**Tasks**

- [x] Create the folder layout from architecture §7 (`src/restaurant_recs/`, `tests/`, `evals/`, `prompts/`, `data/raw/`, `data/processed/`).
- [x] Create `pyproject.toml` with the dependencies: `datasets`, `pandas`, `pyarrow`, `pydantic>=2`, `pydantic-settings`, `groq`, `streamlit`, `pyyaml`; dev: `pytest`, `ruff`.
- [x] Create a virtual environment and run `pip install -e ".[dev]"`.
  - *As built:* the environment lives outside OneDrive (`~\venvs\restaurant-recs`) because of Windows' path-length limit; see the README.
- [x] Add `.gitignore` entries: `.env`, `data/raw/`, `data/processed/*.parquet`, `.venv/`, `__pycache__/`.
- [x] Write `config.py` with a `Settings` class (pydantic-settings):
  - `groq_api_key` (secret), `llm_model = "openai/gpt-oss-120b"`, `llm_reasoning_effort = "medium"`
  - `budget_low_max`, `budget_medium_max` (set to 300 / 600 in Phase 1 from the data)
  - `min_candidates = 8`, `top_k_candidates = 20`, `default_top_n = 5`
  - `data_dir`, `prompt_version = "system_v1"`
- [x] Write `.env.example` with the non-secret settings above (no keys).
- [x] Set up credentials: `GROQ_API_KEY` as a user environment variable or in `.env`.
- [x] Smoke test: a short script that sends "Say hello" to the configured Groq model and prints the reply.
- [x] Initialise git and make the first commit.

**Exit criteria**

- `pytest` runs (zero tests is fine) and `ruff check` passes.
- The smoke-test script gets a reply from the Groq model.

---

## Phase 1: Data Ingestion

**Goal:** a cleaned, deduplicated restaurant table on disk that loads in under a second. *(Architecture §2, §5.1, §5.2)*

**Tasks**

1. **Explore first** (notebook or scratch script, not committed as product code):
   - [x] Load with `datasets.load_dataset("ManikaSaini/zomato-restaurant-recommendation", split="train")`.
   - [x] Confirm the 17 columns and about 51.7k rows.
   - [x] List the distinct values of `listed_in(city)` and `location` to confirm the data is Bangalore-only.
   - [x] Count the distinct `rate` values (expect "NEW", "-", "x.x/5" and "x.x /5").
   - [x] Print the distribution of `approx_cost(for two people)`: min, max, 40th and 80th percentiles.
   - [x] Count duplicates on `(name, address)`.
2. **Cleaning functions** in `ingestion/cleaning.py`, each a small pure function:
   - [x] `parse_rating(str) -> float | None`
   - [x] `parse_cost(str) -> int | None`
   - [x] `split_list(str) -> list[str]` (comma split, strip, drop empties and duplicates; keep original spelling, see E1.33)
   - [x] `parse_yes_no(str) -> bool`
   - [x] `parse_reviews(str, max_reviews=3, max_chars=300) -> list[str]`: use `ast.literal_eval` inside try/except, strip "RATED" prefixes, and return `[]` on failure
   - [x] `budget_tier(cost, low_max, medium_max) -> "low" | "medium" | "high" | None`
   - [x] `make_restaurant_id(name, address) -> str` (first 10 hex chars of SHA-1)
3. **Pipeline** in `ingestion/build.py`:
   - [x] Select and rename columns to the `Restaurant` schema (architecture §5.1); drop `url`, `phone`, `menu_item`.
   - [x] Apply the cleaning functions.
   - [x] Deduplicate: group by lower-cased `(name, address)`, keep the row with the most votes, and merge `listing_types`.
   - [x] Validate each row against the `Restaurant` Pydantic model. Log and count rows that fail; don't crash.
   - [x] Write `data/processed/restaurants.parquet`.
   - [x] Write `data/processed/lookups.json`: sorted locations, sorted cuisines (each with a restaurant count), and the budget cut-offs used.
   - [x] Print a summary: rows in, rows after dedup, rows dropped, null-rating count, tier counts.
4. **Set the budget cut-offs:** compare the 40th and 80th percentiles from step 1 with the defaults (500 / 1,200). Update `config.py` if they differ a lot.
5. **Models** in `models.py`: the `Restaurant` class.
6. **Repository** in `repository.py`: `load_restaurants()` (reads the Parquet once), `get_locations()`, `get_cuisines()`.

**Tests** (`tests/test_cleaning.py`, with `fixtures/sample_rows.csv` holding about 20 hand-picked raw rows):

- `parse_rating`: `"4.1/5"` → 4.1, `"4.1 /5"` → 4.1, `"NEW"` → None, `"-"` → None, `None` → None.
- `parse_cost`: `"1,200"` → 1200, `"300"` → 300, `""` → None.
- `parse_reviews`: valid string → ≤ 3 items of ≤ 300 chars; malformed string → `[]`.
- Dedup: two fixture rows with the same name and address become one, with both listing types.
- `budget_tier` at each boundary value.

**Exit criteria**

- `python -m restaurant_recs.ingestion.build` runs end to end and writes both files.
- The Parquet file is a few tens of MB at most and loads in < 1 s.
- The summary numbers look sensible (expect roughly 10–15k unique restaurants).
- All cleaning tests pass.

**Risks**

| Risk | Mitigation |
|---|---|
| The 574 MB download is slow or fails | Cache under `data/raw/`; the build only needs to run once |
| `reviews_list` strings won't parse | Fall back to `[]`; reviews are optional context |
| Many rows have no rating | Keep them in storage; the retrieval filter excludes them |

---

## Phase 2: Candidate Retrieval

**Goal:** given `UserPreferences`, return up to 20 ranked candidates and a list of any relaxations applied. *(Architecture §5.3, §5.4)*

**Tasks**

- [x] Add `UserPreferences` to `models.py` (architecture §5.3). Rejecting a location not in the data is done by `Retriever.normalise`, which has the data loaded.
- [x] `extras.py`: `parse_extras(text) -> set[Signal]` using the keyword table in architecture §5.3, plus `match_ratio(restaurant, signals) -> float`.
- [x] `retrieval.py`:
  - [x] `apply_hard_filters(df, prefs) -> DataFrame` (location, any-of cuisine, min rating, budget tier).
  - [x] `retrieve(prefs) -> RetrievalResult(candidates, relaxations, total_matched)`:
    - Run the hard filters.
    - If fewer than `min_candidates` pass, relax one constraint at a time in this order: widen budget → lower rating by 0.5 (floor 3.0) → widen to `area` → drop cuisine. Record each relaxation as a readable string.
    - If still empty, return an empty result.
  - [x] `pre_score(df, signals)`: 0.55 × normalised rating + 0.25 × normalised log(votes) + 0.20 × extras match.
  - [x] Sort by score and keep the top `top_k_candidates`.
- [x] A small CLI for manual checks: `python -m restaurant_recs.retrieval --location Indiranagar --cuisine Italian --budget medium --min-rating 4`.

**Tests** (`tests/test_retrieval.py`, on a small in-memory DataFrame):

- Each hard filter on its own removes the right rows.
- Cuisine matching is any-of and case-insensitive.
- Relaxation happens in the documented order and stops once enough candidates pass.
- Impossible filters return an empty result with every relaxation recorded.
- A restaurant matching "quick service" ranks above an otherwise identical one that doesn't.
- No more than `top_k_candidates` are returned.

**Exit criteria**

- All retrieval tests pass.
- Manual checks of 5 real preference combinations give believable candidates.
- Retrieval takes < 50 ms per request.

---

## Phase 3: LLM Recommendation Engine

**Goal:** turn candidates into ranked, explained recommendations that never show invented facts and still work when the LLM is down. *(Architecture §5.5–§5.8)*

**Tasks**

1. **Prompt**
   - [x] Write `prompts/system_v1.txt` (architecture §5.5).
   - [x] `prompting.py`: `build_user_message(prefs, candidates, relaxations) -> str`. It wraps the sections in `<preferences>`, `<relaxations>` and `<candidates>` tags, serialises candidates as compact JSON with an `id` key, and shows the budget with its INR range.
2. **Output and result schemas** in `models.py`:
   - [x] `RankedPick`, `LLMRecommendation` (architecture §5.6). No `rank` field: list order is the ranking.
   - [x] `Recommendation`, `RecommendationResult` (architecture §5.7).
3. **LLM client** in `llm.py`:
   - [x] `rank(system, user_message, top_n) -> LLMRecommendation`, using `client.chat.completions.create(...)` with `response_format` `json_schema` + `strict: True` built from `LLMRecommendation.model_json_schema()`, `reasoning_effort=settings.llm_reasoning_effort`, `include_reasoning=False` (architecture §5.6).
   - [x] Make the schemas strict-mode compatible: every field required (nullable instead of optional), `extra="forbid"`. Add a test that the generated JSON schema meets these rules.
   - [x] Check `finish_reason == "stop"` before parsing; anything else (e.g. `length`) is a failure.
   - [x] Catch `AuthenticationError`/`PermissionDeniedError` (log as a config error), then `RateLimitError`, `APIStatusError`, `APIConnectionError`, and raise one internal `LLMUnavailable` error for all of them.
   - [x] Return the token usage and latency for logging.
   - [x] Limit `restaurant_id` to the candidate ids with an `enum` in the per-request schema.
4. **Orchestration** in `recommender.py`:
   - [x] `recommend(prefs) -> RecommendationResult`: retrieve → if empty, return early → build prompt → `rank` → validate → join.
   - [x] Validation: drop IDs not in the candidate set (log them), remove duplicates, re-number ranks, and top up from the pre-scored list with `source="fallback"`.
   - [x] Join name, cuisines, rating, votes and cost from the `Restaurant` record.
   - [x] Deterministic fallback when `LLMUnavailable` is raised: top `top_n` by pre-score with templated explanations (architecture §5.8).
5. **Manual run:** a script that calls `recommend()` for 3 preference sets and prints the results (`scripts/try_recommend.py`).

**Tests** (`tests/test_prompting.py`, `tests/test_recommender.py`; LLM mocked, no network):

- The prompt contains every candidate ID, the extras text verbatim, and the relaxation list.
- A mocked response containing an unknown ID → that ID is dropped and the list is topped up.
- A mocked response with a duplicate ID → it is removed.
- A mocked `APIConnectionError` → the fallback result has `source="fallback"` and templated text.
- No candidates → the LLM is never called.

**Exit criteria**

- A real end-to-end call returns `top_n` valid picks, each with an explanation and a summary.
- With the network turned off, `recommend()` still returns results through the fallback.
- All tests pass.

**Risks**

| Risk | Mitigation |
|---|---|
| Explanations are generic | Prompt requires citing concrete data; tuned in Phase 5 |
| Latency feels slow | Spinner in the UI; try `LLM_REASONING_EFFORT=low` or `gpt-oss-20b` in Phase 5 |
| Groq rate limits hit during testing | SDK retries, then the deterministic fallback; cache responses (Phase 6) |
| Model invents facts in explanations | Facts are shown from the dataset; eval checks in Phase 5 |

---

## Phase 4: User Interface

**Goal:** a Streamlit app where a user enters preferences and sees recommendation cards. *(Architecture §5.3, §5.9)*

**Tasks**

- [x] `ui/app.py`:
  - [x] Load the restaurants and lookups once with `st.cache_data` / `st.cache_resource`.
  - [x] Sidebar form:
    - Location: `selectbox` with search.
    - Budget: `radio`, labelled with INR ranges.
    - Cuisine: `multiselect`.
    - Minimum rating: `slider` (0–5, step 0.5).
    - Additional preferences: `text_input`.
    - Number of results: 3–10.
  - [x] On submit: build `UserPreferences` and call `recommend()` inside `st.spinner("Finding restaurants…")`.
  - [x] Results area:
    - AI summary at the top.
    - Relaxation notice (`st.info`) if any constraints were relaxed.
    - One card per recommendation (architecture §5.9): rank, name, rating and votes, cuisines, ₹ cost for two, restaurant type and services, "Why we picked it" explanation, caveat line.
    - "Also worth considering" label on cards filled from the pre-scored list.
    - "AI explanations unavailable" notice when the deterministic fallback was used.
    - "How we picked these" expander: candidate count, filters, relaxations, model.
  - [x] Empty state: a clear message plus a suggestion to loosen the filters.
  - [x] Validation errors (e.g., no location chosen) shown inline, not as a stack trace.

**Tests**

- Manual checklist: run 5 preference sets, including one that triggers relaxation and one with no results.
- Optional: `streamlit.testing.v1.AppTest` smoke test that the app loads and the form renders.

**Exit criteria**

- `streamlit run src/restaurant_recs/ui/app.py` works from a clean checkout after the ingestion step.
- Every card shows the five required fields: name, cuisine, rating, estimated cost and AI explanation.
- The relaxation notice, fallback notice and empty state all display correctly.

---

## Phase 5: Evaluation and Tuning

**Goal:** measure recommendation quality, then choose the prompt, model and reasoning effort from evidence. *(Architecture §8)*

**Tasks**

- [x] Write `evals/scenarios.yaml` with 15–25 scenarios that cover:
  - Several locations, all three budget tiers, popular and rare cuisines.
  - Extras that map to columns ("quick service", "buffet", "delivery").
  - Extras with no column ("family-friendly", "romantic", "good for groups").
  - Strict filters that force relaxation.
- [x] Write automated checks for each scenario (`evals/run_eval.py`):
  - Every pick is in the candidate set.
  - Picks respect the budget and minimum rating, unless a relaxation was recorded.
  - The number of picks equals `top_n`.
  - The explanation is 2–3 sentences and mentions at least one concrete figure (rating, cost or dish).
  - Mapped extras: at least half the picks satisfy them, or the caveats explain why not.
  - Unmapped extras with no evidence: a caveat says so.
  - Relaxation scenarios: the relaxation is mentioned.
- [x] Record pass rate, average latency and token usage per run in `evals/results/<date>-<prompt>-<model>-<effort>.json`.
- [x] Run the evals with `openai/gpt-oss-120b` at `medium` and `low` reasoning effort, and with `openai/gpt-oss-20b` at `medium`. Choose the default: the cheaper or faster setting, unless it loses noticeable quality.
  - *As run:* the free tier's daily token limit per model allowed four runs: v1 on `120b`/`low` and `20b`/`medium`, then v2 on `120b`/`medium` and `20b`/`medium`. Results are in architecture §8.
- [x] Read 5–10 outputs by eye for tone and usefulness. Revise the prompt as `system_v2.txt` if needed and re-run.
  - *Done:* `system_v2` adds rules on evidence for extras and on rupees, after v1 claimed qualities the data didn't show.
- [x] Update `config.py` and `.env.example` with the chosen settings: `openai/gpt-oss-20b`, `medium`, `system_v2`.

**Exit criteria**

- The eval runner produces a pass-rate report.
- The default prompt version, model and reasoning effort are chosen and recorded, with the eval results to back them.
- No eval run shows a recommendation outside the candidate set.

---

## Phase 6: Polish and Hand-off

**Goal:** someone else can run, understand and demo the project.

**Tasks**

- [x] Cache identical requests: hash of normalised `UserPreferences`, about 10 minutes, in memory.
  - *As built:* `cache.py`. The key also covers prompt version, model, effort and data build; fallback and empty results aren't cached; LRU of 256 entries (architecture §9).
- [x] Structured logging per request: preferences, candidate count, relaxations, prompt version, model, effort, latency, token usage, dropped IDs, fallback used.
  - *As built:* one `recommendation {json}` line per request; the extras text is logged only as its length and parsed signals (architecture §10).
- [x] README:
  - What the project does and a screenshot.
  - Setup: install, `GROQ_API_KEY`, ingestion, run.
  - Config options.
  - Known limits: Bangalore-only data, ratings as of the dataset snapshot.
  - How to run tests and evals.
- [x] Run `ruff` and `pytest` and check that both pass.
- [x] Record a short demo (or a set of screenshots) covering a normal query, a relaxed query and the fallback.
  - *Done:* `docs/screenshots/`, taken by `scripts/take_screenshots.py` from the running app.
- [x] Note future extensions (architecture §12) as GitHub issues or a TODO list.
  - *Done:* `TODO.md`, which also lists the quality gaps the evaluation found.
- [x] *Added during the demo:* retry once when Groq rejects the model's JSON (400 `json_validate_failed`), which `gpt-oss-20b` hit in the eval and in the demo (`LLM_GENERATION_RETRIES`).

**Exit criteria**

- A new user can go from clone to a working app by following only the README.
- All tests pass; the latest eval report is committed.

---

## Definition of Done (whole project)

- [x] The dataset is loaded from Hugging Face, cleaned, deduplicated and stored.
- [x] The user can enter location, budget, cuisine, minimum rating and extra preferences.
- [x] Code filters the data, and the LLM ranks and explains it using a designed, versioned prompt.
- [x] Results show name, cuisine, rating, estimated cost and an AI explanation, plus a summary.
- [x] Invented restaurants can't reach the user; facts shown always come from the dataset.
- [x] The app still works (with templated explanations) when the LLM is unavailable.
- [x] Unit tests and the scenario eval pass; the README explains setup and limits.
  - *Note:* all unit tests pass. The scenario eval passes 14 of 18 scenarios (78%) with the defaults, and never shows a restaurant from outside the shortlist; the 4 failures are listed under Known limits in the README and in `TODO.md`.
