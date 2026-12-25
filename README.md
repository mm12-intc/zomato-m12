# Bangalore Restaurant Finder (Zomato + Groq)

An AI-powered restaurant recommender. You choose a Bangalore neighbourhood, a budget, cuisines, a minimum rating and anything else that matters ("breakfast with family", "quick service"). The app filters 12,450 restaurants from a Zomato dataset down to a shortlist, then an LLM on Groq picks the best ones and explains why each fits.

![A normal query: five South Indian breakfast places in Jayanagar, each with an AI explanation and a note](docs/screenshots/1-normal-query.png)

Design documents are in [Documents/](Documents/): the [problem statement](Documents/ProblemStatement.md), [architecture](Documents/architecture.md), [implementation plan](Documents/implementation-plan.md) and [edge cases](Documents/edge-case.md).

## How it works

1. **Filter (plain code).** The restaurants that match your location, cuisines, rating and budget are found, and up to 20 are shortlisted by rating, votes and how well they match your extra wishes. If too few match, the filters are loosened one step at a time (budget, then rating, then nearby areas, then cuisine), and the app says which.
2. **Rank and explain (LLM).** The shortlist goes to the model (`openai/gpt-oss-20b` on Groq by default), which picks the best ones and writes 2–3 sentences on each, plus a note when the data doesn't support something you asked for.
3. **Check and show.** The model can only answer with restaurant IDs from the shortlist. A pick whose explanation talks about a different shortlisted restaurant is dropped and the list is topped up, and a summary that names a restaurant not shown is hidden. The name, rating, cost and cuisines on each card always come from the dataset, never from the model's text.
4. **Fallback.** If Groq can't be reached or is over its limit, you still get the top restaurants with short descriptions built from the data, and the app says the AI explanations are unavailable.

More screenshots: [filters loosened](docs/screenshots/2-relaxed-filters.png) and [the fallback without AI](docs/screenshots/3-fallback-no-ai.png).

## Setup

### 1. Install Python 3.11 or newer

Windows: install from [python.org](https://www.python.org/downloads/) or run `winget install Python.Python.3.12`. Then open a new terminal and check:

```powershell
py -3.12 --version
```

macOS / Linux: install Python 3.11+ with your package manager and check `python3 --version`.

### 2. Create a virtual environment and install

Windows (PowerShell). Create the environment at a **short path outside OneDrive**. Inside a long OneDrive path, the install can fail because some package files go over Windows' 260-character path limit.

```powershell
py -3.12 -m venv $env:USERPROFILE\venvs\restaurant-recs
& $env:USERPROFILE\venvs\restaurant-recs\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[ui,build,dev]"
```

If PowerShell blocks `Activate.ps1`, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once. In VS Code, choose this interpreter with **Python: Select Interpreter** → `~\venvs\restaurant-recs\Scripts\python.exe`.

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[ui,build,dev]"
```

The groups add the Streamlit app (`ui`), the data build (`build`) and the test tools (`dev`). A plain `pip install -e .` installs only what the web API needs, which is what Vercel installs.

Behind a corporate proxy? See [Corporate networks](#corporate-networks) first.

### 3. Add your Groq API key

Create a key at [console.groq.com/keys](https://console.groq.com/keys) (it starts with `gsk_`). Then use one of these:

- **Windows user environment variable (recommended):** stored once for your account, outside the project folder, so OneDrive never syncs it. Open a new terminal afterwards.

  ```powershell
  setx GROQ_API_KEY "gsk_..."
  ```

- **`.env` file:** copy `.env.example` to `.env` and fill in `GROQ_API_KEY=`. `.env` is git-ignored, but it lives in the project folder, so OneDrive syncs it.
- **This terminal only:** `$env:GROQ_API_KEY = "gsk_..."` (PowerShell) or `export GROQ_API_KEY=gsk_...` (bash).

An environment variable takes priority over `.env`. Never commit a key or paste it into chats or tickets. If one leaks, revoke it at console.groq.com and create a new one.

Check the key and the connection:

```powershell
python scripts/smoke_test.py
```

It sends one short message to the model and prints the reply, or says what's wrong (missing or invalid key, model name, network).

### 4. Build the restaurant data

```powershell
python -m restaurant_recs.ingestion.build
```

The built files are already in the repository, so you only need this to rebuild them. The first run downloads the Zomato dataset (574 MB) from Hugging Face into `~/.cache/huggingface`; later runs reuse it. It writes `data/processed/restaurants.parquet` (about 4 MB) and `data/processed/lookups.json`, and prints a summary. Run the tests and commit both files after a rebuild: the Vercel deployment uses them. It takes about 20–40 seconds after the download.

What the build does:

- **Deduplicates:** the source has 51,717 rows because most restaurants are listed several times; each appears once afterwards.
- **Cleans:** parses ratings ("4.1/5", "NEW") and costs ("1,200").
- **Repairs text:** fixes garbled characters (e.g. "CafÃƒÂ…" → "Café").
- **Trims reviews:** keeps 3 short review snippets per restaurant.
- **Assigns budget tiers:** low ≤ ₹300, medium ≤ ₹600, high > ₹600 for two.

The dataset version is pinned in `config.py` (`dataset_revision`), so rebuilding always gives the same result. If you skip this step, the app says the data is missing and how to build it.

### 5. Run the app

There are two front ends over the same recommender. Run either from the project folder.

**Web version** (what is deployed on Vercel; see [Documents/deployment.md](Documents/deployment.md)):

```powershell
uvicorn app:app --reload --port 8000
```

Open http://localhost:8000. The page is in `public/` and the API in `src/restaurant_recs/web/api.py`.

**Streamlit version** (local only):

```powershell
streamlit run src/restaurant_recs/ui/app.py
```

Open http://localhost:8501. Choose a neighbourhood and your preferences in the sidebar and press **Get recommendations**. A request takes about 3–10 seconds.

- **Local only.** Both listen on this computer only (`.streamlit/config.toml`, and uvicorn's default address), because every request uses your Groq quota. To share it on your network on purpose, change `address` there.
- **Repeat questions are instant.** The same question within 10 minutes reuses the earlier answer without calling Groq; "How we picked these" says so.
- **Rate limits.** Groq's free tier allows about 8,000 tokens per minute, and one request uses 5–7k. A second request within a minute may come back without AI explanations; the app says so, and trying again a minute later works.
- **Restart after a data rebuild.** The app loads the data once, so restart it after running the build again.

## Configuration

Every setting has a default; change one by setting an environment variable or a line in `.env` (copy `.env.example`).

| Setting | Default | What it does |
|---|---|---|
| `GROQ_API_KEY` | — | Your Groq key (required for AI explanations) |
| `ACCESS_CODE` | — | Web version only: when set, the page asks for this code before searching. Use it on a public deployment |
| `LLM_MODEL` | `openai/gpt-oss-20b` | Groq model; chosen from the evaluation. `openai/gpt-oss-120b` also works |
| `LLM_REASONING_EFFORT` | `medium` | `low`, `medium` or `high`: how much the model thinks before answering |
| `LLM_TIMEOUT_SECONDS` | `60` | Give up on a Groq request after this long |
| `LLM_MAX_RETRIES` | `2` | Retries on rate limits and server errors (by the Groq SDK) |
| `LLM_GENERATION_RETRIES` | `1` | Extra tries when Groq rejects the model's JSON output |
| `LLM_MAX_COMPLETION_TOKENS` | `4000` | Output cap, including hidden reasoning tokens |
| `PROMPT_CHAR_BUDGET` | `12000` | Characters of restaurant data per prompt; keeps requests under the per-minute token limit |
| `BUDGET_LOW_MAX`, `BUDGET_MEDIUM_MAX` | `300`, `600` | Budget tiers in ₹ for two. Rebuild the data after changing them |
| `MIN_CANDIDATES` | `8` | Loosen the filters when fewer restaurants than this match |
| `TOP_K_CANDIDATES` | `20` | Size of the shortlist sent to the model |
| `DEFAULT_TOP_N` | `5` | Results shown by default (the app lets you choose 3–10) |
| `CACHE_TTL_SECONDS` | `600` | Reuse answers to identical requests for this long; `0` turns the cache off |
| `CACHE_MAX_ENTRIES` | `256` | Most answers kept in the cache |
| `DATA_DIR`, `PROMPTS_DIR` | `data`, `prompts` | Folders, relative to the project folder |
| `PROMPT_VERSION` | `system_v2` | Which `prompts/<version>.txt` system prompt to use |

## Known limits

- **Bangalore only.** The dataset covers Bangalore neighbourhoods and nothing else.
- **A snapshot.** Ratings, prices and even whether a restaurant is still open are as of when the dataset was collected, not today.
- **New restaurants are mostly hidden.** About a quarter of restaurants have no rating yet. They appear only when the minimum rating is 0, and then below the rated ones. Neighbourhoods where nothing is rated yet (Jakkur) aren't offered.
- **"Nearby" uses Zomato's browsing zones,** which are sometimes far from a small neighbourhood (Kengeri is filed under Kalyan Nagar's zone). The cards always show each restaurant's real neighbourhood.
- **Extra wishes are judged from limited data.** "Family-friendly" or "romantic" can only be read from a few review snippets, the restaurant type and popular dishes. The model is told to say when there's no evidence, and usually does, but it still sometimes claims a quality the data doesn't show.
- **Rare wishes can give fewer AI picks.** When only a few places match a wish (e.g. "buffet"), the model may pick only those; the remaining cards are filled from the shortlist with a short data-based description ("Also worth considering").
- **Popular places are favoured.** The shortlist score rewards many votes, so big, well-known places rank high. At most 2 branches of the same chain are shortlisted.
- **Free-tier Groq limits** (about 8,000 tokens per minute and 200,000 per day per model) allow roughly one request a minute.

## Tests and evaluation

```powershell
pytest
ruff check .
ruff format --check .
```

The tests need no network or key. The app tests use the built data and are skipped if it isn't there.

The scenario evaluation runs 18 test requests through the whole pipeline with the real model and checks each answer automatically (picks come from the shortlist, filters respected, explanations cite data, missing evidence noted, loosened filters mentioned, and more):

```powershell
python evals/run_eval.py --model openai/gpt-oss-20b --effort medium --prompt system_v2
python evals/run_eval.py --report
```

Results go to `evals/results/<date>-<prompt>-<model>-<effort>.json`; `--report` compares the latest run per configuration. [architecture.md §8](Documents/architecture.md) has the results and why the defaults were chosen (78% of scenarios passed with the defaults; no pick ever came from outside the shortlist).

- **It's slow on purpose.** The runner stays under Groq's free-tier limit of about 8,000 tokens per minute, so a run takes 20–40 minutes. Different models have separate limits, so runs for different models can go at the same time.
- **Daily limit.** When Groq's daily token limit runs out, the runner waits if Groq says the allowance will be back within 45 minutes; otherwise it saves what it has and stops. Run the same command later and it carries on. `--fresh` starts over.
- **Changing a check.** After editing a check in `src/restaurant_recs/evaluation.py`, `python evals/run_eval.py --rescore` re-judges every finished run without calling the model.
- **One scenario.** `--only mg-road-buffet` runs just that scenario.

## Logs

Each request writes one line to the console, starting `recommendation` and followed by JSON: the preferences, how many restaurants matched, which filters were loosened, the prompt version, model and effort, tokens, time taken, any IDs the model made up (dropped), any picks whose explanation was about a different restaurant (also dropped), whether the fallback or the cache was used, and Groq's request ID. The free-text wishes are not logged, only their length and the signals read from them ("quick service"), since people sometimes type personal details there. The API key is never logged.

## Other tools

- **Try retrieval only:** `python -m restaurant_recs.retrieval --location Indiranagar --cuisine Italian --budget medium --min-rating 4` prints the shortlist that would go to the model and any loosened filters. Add `--extras "quick service"` to see how wishes change the order.
- **Try the recommender from the command line:** `python scripts/try_recommend.py --only 1` runs one example request and prints the picks, explanations, tokens and timing.
- **Retake the screenshots:** `pip install -e ".[screenshots]"`, start the app twice as described at the top of `scripts/take_screenshots.py`, then run `python scripts/take_screenshots.py`. It uses Microsoft Edge (or `--browser chrome`).

## Corporate networks

- **Proxy:** `pip`, Hugging Face downloads and the Groq SDK all use the `HTTPS_PROXY` / `https_proxy` environment variable. Set it if your network needs a proxy.
- **SSL errors** (`CERTIFICATE_VERIFY_FAILED`): your network may inspect HTTPS traffic. Ask IT for the company CA bundle and set `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` to its path.

## OneDrive

If the project lives in a OneDrive folder, sync can lock large generated files. Keep the virtual environment outside OneDrive (step 2), and if downloads or the data build fail with "file in use" errors, set `HF_HOME` (Hugging Face cache) and `DATA_DIR` (in `.env`) to a folder outside OneDrive, such as `C:\dev\restaurant-data`.

## Project layout

```text
├── Documents/            design documents
├── docs/screenshots/     screenshots used in this README
├── src/restaurant_recs/  application package
│   ├── config.py         settings (env vars and .env)
│   ├── ingestion/        dataset build
│   ├── repository.py     loads the built data
│   ├── extras.py         free-text wishes → signals
│   ├── retrieval.py      filters, loosening, shortlist scoring
│   ├── prompting.py      prompt building
│   ├── llm.py            Groq client
│   ├── recommender.py    shortlist → LLM → checks → fallback, logging
│   ├── cache.py          cache for repeat requests
│   ├── evaluation.py     automated checks for the scenario evaluation
│   ├── ui/               Streamlit app and display helpers (shared with the web API)
│   └── web/              web API (FastAPI) for the Vercel deployment
├── prompts/              versioned system prompts
├── evals/                scenarios, evaluation runner and saved results
├── scripts/              smoke test, command-line recommender, screenshots
├── tests/                pytest tests
├── public/               web page (HTML, CSS, JavaScript) served by Vercel's CDN
├── app.py                Vercel entrypoint for the web API
├── vercel.json           Vercel settings: function limits, security headers
├── .streamlit/           Streamlit settings (local-only server)
├── TODO.md               possible future work
└── data/                 raw/ (git-ignored) and processed/ (committed) data
```
