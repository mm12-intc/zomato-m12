# Restaurant Recommendations (Zomato + Groq)

An AI-powered restaurant recommender. It filters the Zomato Bangalore dataset to match your preferences, then uses an LLM on Groq (default: `openai/gpt-oss-20b`, chosen from the evaluation results) to rank the best options and explain why each one fits.

Design documents are in [Documents/](Documents/): the [problem statement](Documents/ProblemStatement.md), [architecture](Documents/architecture.md), [implementation plan](Documents/implementation-plan.md) and [edge cases](Documents/edge-case.md).

> **Status:** Phases 0–4 are done: setup, data ingestion, candidate retrieval, the LLM recommender and the web app. Evaluation (Phase 5) and polish (Phase 6) come next.

## Setup

### 1. Install Python 3.11 or newer

Windows: install from [python.org](https://www.python.org/downloads/) or run `winget install Python.Python.3.12`. Then open a new terminal and check:

```powershell
py -3.12 --version
```

### 2. Create a virtual environment and install

Windows (PowerShell). Create the environment at a **short path outside OneDrive**. Inside a long OneDrive path, the install can fail because some package files go over Windows' 260-character path limit.

```powershell
py -3.12 -m venv $env:USERPROFILE\venvs\restaurant-recs
& $env:USERPROFILE\venvs\restaurant-recs\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

In VS Code, choose this interpreter with **Python: Select Interpreter** → `~\venvs\restaurant-recs\Scripts\python.exe`.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.

### 3. Add your Groq API key

Create a key at [console.groq.com/keys](https://console.groq.com/keys) (it starts with `gsk_`). Then use one of these:

- **Windows user environment variable (recommended):** stored once for your account, outside the project folder, so OneDrive never syncs it. Open a new terminal afterwards.

  ```powershell
  setx GROQ_API_KEY "gsk_..."
  ```

- **`.env` file:** copy `.env.example` to `.env` and fill in `GROQ_API_KEY=`. `.env` is git-ignored, but it lives in the project folder, so OneDrive syncs it.
- **This terminal only:** `$env:GROQ_API_KEY = "gsk_..."`

An environment variable takes priority over `.env`. Never commit a key or paste it into chats or tickets. If one leaks, revoke it at console.groq.com and create a new one.

### 4. Optional settings

Copy `.env.example` to `.env` to change the model, reasoning effort, budget tiers or folders. Every setting except the key has a default.

### 5. Check that it works

```powershell
pytest
ruff check .
python scripts/smoke_test.py
```

The smoke test sends one short message to the Groq model and prints the reply. If it fails, it says why (missing or invalid key, model name, network).

### 6. Build the restaurant data

```powershell
python -m restaurant_recs.ingestion.build
```

The first run downloads the Zomato dataset (574 MB) from Hugging Face into `~/.cache/huggingface`; later runs reuse it. It writes `data/processed/restaurants.parquet` (about 4 MB, 12,450 restaurants) and `data/processed/lookups.json`, and prints a summary. It takes about 20–40 seconds after the download.

What the build does:

- **Deduplicates:** each restaurant appears once (the source lists most restaurants several times).
- **Cleans:** parses ratings ("4.1/5", "NEW") and costs ("1,200").
- **Repairs text:** fixes garbled characters (e.g. "CafÃƒÂ…" → "Café").
- **Trims reviews:** keeps 3 short review snippets per restaurant.
- **Assigns budget tiers:** low ≤ ₹300, medium ≤ ₹600, high > ₹600 for two (change these in `.env`).

The dataset version is pinned in `config.py` (`dataset_revision`), so rebuilding always gives the same result.

### 7. Try candidate retrieval

```powershell
python -m restaurant_recs.retrieval --location Indiranagar --cuisine Italian --budget medium --min-rating 4
```

This prints the up-to-20 restaurants that would be passed to the LLM, the filters that were loosened if too few matched, and how long it took. Repeat `--cuisine` for several cuisines, and add `--extras "quick service, home delivery"` to see how extras change the order.

### 8. Try the recommender

```powershell
python scripts/try_recommend.py --only 1
```

This runs the whole pipeline for an example request: retrieval, one Groq call, and the checks on the reply. It prints each pick with the LLM's explanation, the summary, token counts and timing. Without `--only` it runs three examples, waiting 45 seconds between them because Groq's free tier allows about 8,000 tokens per minute and one request uses 5–7k.

If the LLM can't be reached (no key, rate limit, network down), you still get the top restaurants with explanations built from the data, and the output says why. To see this, point the client at a dead proxy for one run: `$env:HTTPS_PROXY = "http://127.0.0.1:9"`, then run the command again in that terminal.

### 9. Run the web app

```powershell
streamlit run src/restaurant_recs/ui/app.py
```

Run it from the project folder, then open http://localhost:8501. Choose a neighbourhood and your preferences in the sidebar and press **Get recommendations**. Each request takes about 5–10 seconds.

- **Local only.** `.streamlit/config.toml` makes the app listen on this computer only, because every request uses your Groq quota. To share it on your network on purpose, change `address` there.
- **Rate limits.** Groq's free tier allows about 8,000 tokens per minute, and one request uses 5–7k. A second request within a minute may come back without AI explanations; the app says so, and trying again a minute later works.
- **Restart after a data rebuild.** The app loads the data once, so restart it after running the build again.
- **Refreshing the page clears the form and results.**

### 10. Run the evaluation

```powershell
python evals/run_eval.py --model openai/gpt-oss-20b --effort medium --prompt system_v2
python evals/run_eval.py --report
```

The first command runs the 18 scenarios in `evals/scenarios.yaml` through the whole pipeline with the real model, checks each answer automatically, and saves everything to `evals/results/<date>-<prompt>-<model>-<effort>.json`. The second compares the latest saved run for each configuration.

- **It's slow on purpose.** The runner keeps under Groq's free-tier limit of about 8,000 tokens per minute, so a run takes 20–40 minutes. Different models have separate limits, so runs for different models can go at the same time.
- **Daily limit.** If Groq's daily token limit runs out, the runner waits when Groq says the allowance will be back within 45 minutes; otherwise it saves what it has and stops. Run the same command later (for example the next day) and it carries on from where it stopped. `--fresh` starts over.
- **Changing a check.** After editing a check in `src/restaurant_recs/evaluation.py`, run `python evals/run_eval.py --rescore` to re-judge every finished run without calling the model again.
- **One scenario.** `--only mg-road-buffet` runs just that scenario.
- **Results so far.** See architecture.md §8 for the configurations compared and why `openai/gpt-oss-20b` at `medium` with `system_v2` is the default.

## Corporate networks

- **Proxy:** `pip`, Hugging Face downloads and the Groq SDK all use the `HTTPS_PROXY` / `https_proxy` environment variable. Set it if your network needs a proxy.
- **SSL errors** (`CERTIFICATE_VERIFY_FAILED`): your network may inspect HTTPS traffic. Ask IT for the company CA bundle and set `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` to its path.

## OneDrive

If the project lives in a OneDrive folder, sync can lock large generated files. Keep the virtual environment outside OneDrive (step 2), and if downloads or the data build fail with "file in use" errors, set `HF_HOME` (Hugging Face cache) and `DATA_DIR` (in `.env`) to a folder outside OneDrive, such as `C:\dev\restaurant-data`.

## Project layout

```text
├── Documents/            design documents
├── src/restaurant_recs/  application package
│   ├── config.py         settings (env vars and .env)
│   ├── ingestion/        dataset build (Phase 1)
│   ├── extras.py         free-text extras → signals (Phase 2)
│   ├── retrieval.py      filters, relaxation, pre-scoring (Phase 2)
│   ├── prompting.py      prompt building (Phase 3)
│   ├── llm.py            Groq client (Phase 3)
│   ├── recommender.py    retrieve → LLM → validate → fallback (Phase 3)
│   ├── evaluation.py     automated checks for the scenario eval (Phase 5)
│   └── ui/               Streamlit app and display helpers (Phase 4)
├── scripts/              one-off scripts (smoke test)
├── tests/                pytest tests
├── .streamlit/          Streamlit settings (local-only server)
├── prompts/              versioned LLM prompts (Phase 3)
├── evals/                scenarios, eval runner and saved results (Phase 5)
└── data/                 raw/ and processed/ data (git-ignored, Phase 1)
```
