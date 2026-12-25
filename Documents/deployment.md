# Deployment: Vercel

This guide explains how to put the restaurant recommender on [Vercel](https://vercel.com). The current app can't be deployed as it is, so the guide covers the code changes first, then the deployment steps, then checks and troubleshooting. It follows the design in [architecture.md](architecture.md); edge-case IDs (E…) refer to [edge-case.md](edge-case.md).

**Status:** the code changes in §3 are done (branch `vercel-deploy`) and checked locally (§4). What's left is the deployment itself (§5) and the checks after it (§6).

Vercel facts in this guide were checked against Vercel's documentation on 25 December 2026 (links in [§10](#10-sources)). Vercel changes its limits from time to time: check the linked pages if something here no longer matches.

---

## 1. Why the Streamlit app can't go to Vercel as it is

The app today is a Streamlit server (`src/restaurant_recs/ui/app.py`). Streamlit keeps one open WebSocket connection per browser tab and holds each user's form and results in server memory, tied to that connection.

Vercel runs Python as **functions**. They do support WebSockets (with Fluid compute), but a connection is closed when the function reaches its maximum duration: 300 seconds on the Hobby plan. A Streamlit page would lose its session every few minutes, and a reconnect can reach a different instance that doesn't have the session. Streamlit is not a framework Vercel supports, so this isn't a route to rely on.

**The plan:** keep all the recommendation code, and replace only the Streamlit screen with:

- a **static web page** (HTML, CSS, JavaScript) built from the Stitch design, served by Vercel's CDN, and
- a small **Python API** (FastAPI) that the page calls, which runs the existing `Recommender`.

Each search is one request and one response, which is exactly what Vercel functions are built for. The Streamlit app stays in the repo for local use.

---

## 2. Target architecture

```
Browser
  │  GET /                      static files from public/ (Vercel CDN)
  │  GET  /api/options          locations, cuisines, budget labels, counts
  │  POST /api/recommend        preferences in, recommendations out
  ▼
Vercel Python function: app.py  ──►  restaurant_recs.web.api (FastAPI)
                                          │
                                          ▼
                     Recommender (unchanged): retrieve → prompt → Groq → validate
                                          │                      │
                          data/processed/ (bundled)        Groq API (GROQ_API_KEY)
```

| Part | Where | New or existing |
|---|---|---|
| Retrieval, prompting, Groq client, validation, cache, logging | `src/restaurant_recs/` | Existing, unchanged |
| Display text (rating, cost, budget labels, notices) | `src/restaurant_recs/ui/formatting.py` | Existing, reused by the API |
| API | `src/restaurant_recs/web/api.py` | New |
| Vercel entrypoint | `app.py` (project root) | New |
| Web page | `public/index.html`, `public/app.css`, `public/app.js` | New |
| Vercel settings | `vercel.json`, `.python-version` | New |
| Built data | `data/processed/restaurants.parquet`, `lookups.json` | Existing, now committed |

**Size check.** Python functions on Vercel may be up to 500 MB unzipped. The runtime packages measured **about 360 MB** installed for Linux on 25 December 2026, mostly pyarrow (about 180 MB), pandas and numpy, plus 4 MB of data. Streamlit and the Hugging Face `datasets` library are not needed at runtime and are kept out of the deployment (§3.1). If the bundle ever gets too large, the biggest saving is dropping pyarrow by storing the data in a format pandas reads without it.

---

## 3. Step 1: Prepare the code

Do these on a branch, then merge to `main` when the local checks in §4 pass.

### 3.1 Dependencies

Vercel installs dependencies from `pyproject.toml`, `requirements.txt` or a `Pipfile`. Its documentation doesn't say which wins when there are several, so use **only `pyproject.toml`** and don't add a `requirements.txt`.

Split the dependencies so a plain install has only what the API needs:

```toml
[project]
requires-python = ">=3.11"
dependencies = [
    "fastapi>=0.115",
    "groq>=1.0",
    "pandas>=2.2",
    "pyarrow>=15",
    "pydantic>=2.6",
    "pydantic-settings>=2.2",
    "pyyaml>=6.0",
]

[project.optional-dependencies]
ui = ["streamlit>=1.35"]          # the local Streamlit app
build = ["datasets>=2.19"]        # python -m restaurant_recs.ingestion.build
dev = ["pytest>=8.0", "ruff>=0.5", "httpx>=0.27", "uvicorn>=0.30"]
screenshots = ["playwright>=1.45"]
```

- Local development then installs everything with `pip install -e ".[ui,build,dev]"`. Update the setup step in the README to match.
- Add a `.python-version` file containing `3.12`. Vercel supports 3.12 to 3.15 and defaults to 3.12; the file pins the version the project is tested with instead of leaving a range to Vercel.

### 3.2 The API: `src/restaurant_recs/web/api.py`

A FastAPI app named `app` with two routes. It only translates between HTTP and the existing code; it adds no recommendation logic.

**`GET /api/options`**: everything the form needs, from `repository.load_lookups()` and the settings.

```json
{
  "restaurant_count": 12450,
  "locations": ["BTM", "Banashankari", "..."],
  "cuisines": ["Afghan", "African", "..."],
  "featured_cuisines": ["South Indian", "North Indian", "Chinese", "Cafe", "Biryani", "Desserts"],
  "budgets": [
    {"value": null, "label": "Any"},
    {"value": "low", "label": "Low (up to ₹300)"},
    {"value": "medium", "label": "Medium (₹301–600)"},
    {"value": "high", "label": "High (over ₹600)"}
  ],
  "max_extras_chars": 500,
  "top_n": {"min": 3, "max": 10, "default": 5}
}
```

- Only locations with at least one rated restaurant, as in the Streamlit app (E1.63).
- Budget labels from `formatting.budget_label`, so they follow `BUDGET_LOW_MAX` and `BUDGET_MEDIUM_MAX`.
- Send `Cache-Control: public, max-age=3600`: the lists only change when the data is rebuilt and redeployed.

**`POST /api/recommend`**: the body is a `UserPreferences` object.

```json
{"location": "Indiranagar", "budget": "medium", "cuisines": ["Italian"],
 "min_rating": 4.0, "extras": "family-friendly, quick service", "top_n": 5}
```

The response is the `RecommendationResult` plus the display text the Streamlit app builds, so the page shows exactly the same wording:

```json
{
  "location": "Indiranagar",
  "top_n": 5,
  "summary": "…",
  "notice": null,
  "relaxations": ["Widened budget from medium to low or medium or high"],
  "loosen_suggestions": [],
  "recommendations": [
    {
      "rank": 1, "name": "The Pizza Bakery", "source": "llm",
      "also_worth_considering": false,
      "cuisines": "Italian · Pizza · Beverages",
      "details": "Casual Dining · Indiranagar · Table booking · Online orders",
      "rating": "★ 4.8 (1,785 votes)", "rated": true,
      "cost": "₹1,200 for two",
      "explanation_label": "Why we picked it",
      "explanation": "…", "caveats": "…"
    }
  ],
  "how_we_picked": {
    "filters": [{"label": "Location", "value": "Indiranagar"}, "…"],
    "candidate_count": 31, "candidates_sent": 20,
    "ranking": "Ranked by openai/gpt-oss-20b (reasoning effort medium, prompt system_v2) in 3.1 s."
  }
}
```

- `notice` is `formatting.fallback_notice(reason)` when the AI was unavailable (E4.17), else `null`.
- `loosen_suggestions` is filled only when there are no recommendations (E4.16).
- The `ranking` line comes from `formatting.ranking_text`, which the Streamlit app now uses too, including the "reused from an identical request" wording for cached answers.
- A long "Anything else?" text is cut to 500 characters, not rejected, as everywhere else (E2.08).
- `/api/options` also returns `access_code_required`, so the page knows whether to ask for the code (§3.7).

**Errors.** Never return a stack trace (E4.01).

| Case | Status | Body |
|---|---|---|
| No location, or the body fails `UserPreferences` validation (rating out of range, unknown budget, unexpected field) | 422 | `{"error": "…"}` with the validation messages joined, as in the app |
| Unknown location or cuisine (`InvalidPreferenceError`) | 400 | `{"error": "…"}` |
| Data files missing (`DataNotBuiltError`) | 500 | `{"error": "Restaurant data not found."}`; log the details |
| Wrong access code (§3.7) | 401 | `{"error": "Wrong access code."}` |

Groq problems are not errors here: the recommender already turns them into the no-AI fallback with a `notice`.

**Other rules:**

- Build one `Recommender` per process (a module-level `functools.lru_cache` function, like `get_recommender()`), so the data loads once per warm instance, not per request.
- Leave logging as it is. The `recommendation {json}` line goes to standard output, which Vercel shows under the project's **Logs**.
- Don't add CORS: the page and the API share one domain.

### 3.3 The entrypoint: `app.py`

Vercel's FastAPI support looks for an `app` variable in a file named `app.py`, `index.py`, `server.py`, `main.py`, `wsgi.py` or `asgi.py` at the project root (or in `src/` or `app/`). Use a root `app.py` that makes the package importable and re-exports the API:

```python
"""Vercel entrypoint: the FastAPI app in restaurant_recs.web.api."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from restaurant_recs.web.api import app  # noqa: E402

__all__ = ["app"]
```

For local runs only, the API also serves the page, with the same security headers that `vercel.json` gives the deployed site, so a local run catches anything those headers would block. Vercel's guide says not to mount `public/` on Vercel (the CDN serves it), and Vercel sets the `VERCEL` environment variable in its functions, so:

```python
# at the end of restaurant_recs/web/api.py, after the /api routes
if not os.environ.get("VERCEL"):
    app.mount("/", StaticFiles(directory=PROJECT_ROOT / "public", html=True), name="site")
```

### 3.4 The web page: `public/`

Rebuild the Stitch screen (`stitch_bangalore_restaurant_finder/code.html`) as three files. It must do everything the Streamlit app does today:

- **Sidebar form:**
  - Searchable location box, filled from `/api/options`.
  - Budget cards.
  - The six featured cuisines as chips, plus a "More cuisines" picker for the other 100.
  - Minimum-rating slider (0–5, step 0.5) and number-of-results slider (3–10).
  - "Anything else?" box with a 0/500 counter.
  - "Get recommendations" button.
- **Welcome screen:** heading, intro text with the restaurant count, the four tiles (a tile fills the form and doesn't search; Coffee also adds "good filter coffee" when "Anything else?" is empty), and the data footnote.
- **Results:**
  - Heading and the AI summary.
  - Fallback warning, loosened-filter notice, and "Only N matches found".
  - Cards with rank, name, cuisines, details, rating and cost.
  - "Why we picked it" for AI picks, "At a glance" for the rest, and "Also worth considering" on top-ups.
  - Notes, a "How we picked these" section (`<details>`), and "Try again with different preferences".
- **Empty state** with the suggestions from `loosen_suggestions` (E4.16).
- **Errors** shown inline in the page, not as an alert box.
- **While waiting**, disable the button and show "Finding restaurants…". The request can take several seconds.

Rules for the page:

- **Put data on the page only with `textContent`**, never `innerHTML`. Restaurant names, reviews and the model's text are untrusted (E4.20, E4.21). This replaces the Markdown escaping (`formatting.plain`) the Streamlit app needs.
- **Don't use the Tailwind CDN script** from the Stitch file in production: it's meant for prototyping and builds the CSS in each visitor's browser. Write `app.css` by hand from the design tokens (colours, radii, spacing and type sizes in the Stitch file's `tailwind.config`), or add a Tailwind build step.
- Keep the Google Fonts links (Plus Jakarta Sans and Material Symbols Outlined). Without internet the page falls back to system fonts.
- Use the design's colours: background `#0F1115`, sidebar `#151820`, cards `#1A1E27`, borders `#2A2F3A`, text `#E8EAED` and `#9AA0A6`, accent `#FF8A3D`, AI teal `#2EC4B6`.

### 3.5 The data

`data/processed/` is git-ignored today, so a deployment from GitHub would have no data. The built files are small (`restaurants.parquet` 4 MB, `lookups.json` 20 KB), so commit them. In `.gitignore`, replace

```
data/processed/*.parquet
data/processed/lookups.json
```

with

```
data/processed/*.tmp
```

and commit both files.

The parquet holds customer review snippets from the Zomato dataset. The deployed site shows them anyway, but committing them also makes them downloadable from the GitHub repository. Keep the repository private if that matters.

**To refresh the data later:** rebuild locally (`python -m restaurant_recs.ingestion.build`), run the tests, commit the two files, and push. Vercel redeploys on push.

### 3.6 `vercel.json`

[`vercel.json`](../vercel.json) does three things:

- **`maxDuration: 90`** for `app.py`, in seconds. Hobby allows up to 300; 90 leaves room for `LLM_TIMEOUT_SECONDS=25` with one retry (§5).
- **`excludeFiles`** keeps what the API doesn't need out of the function bundle: tests, evals, docs, scripts, raw data, the Streamlit app and its CSS, and `public/`. The CDN still serves `public/`.
- **Security headers** on every response:
  - A Content-Security-Policy that allows only the site's own scripts, styles from the site and Google Fonts, and requests to the site's own API. Injected HTML can't load or run anything.
  - `X-Content-Type-Options: nosniff`.
  - `Referrer-Policy: same-origin`.

  The page has no inline scripts or styles, so it works under this policy. `tests/test_api.py` checks that this stays true.

Don't use the old `"public"` property in `vercel.json`. Vercel no longer supports it, and deployments that use it fail.

### 3.7 Protect the Groq quota

On Vercel the app gets a public URL, and every search can spend your Groq quota. Locally, `.streamlit/config.toml` prevents this by listening on your computer only. Choose at least one:

- **Access code (recommended, built in).** Set `ACCESS_CODE` in Vercel. `/api/recommend` then requires a matching `X-Access-Code` header and returns 401 otherwise. The page shows an "Access code" box and keeps the code in `sessionStorage` for the browser tab. When `ACCESS_CODE` is not set, the API is open.
- **Groq limits.** Check your plan's limits and spending settings in the [Groq console](https://console.groq.com). On the free tier, running out of quota means visitors get the no-AI fallback (E4.17), not a bill.
- **Vercel's protection.** Vercel can put deployments behind a login (Settings › Deployment Protection). What's available for production depends on your plan.

The response cache (`CACHE_TTL_SECONDS`) still helps: an identical search within 10 minutes reuses the answer. On Vercel it is per instance, so it only works while a warm instance is reused.

### 3.8 Tests

`tests/test_api.py` uses FastAPI's `TestClient`. It needs no network, because the Groq key is removed or `recommend` is replaced, as in `tests/test_app.py`. It covers:

- `/api/options` returns rated locations only, and the featured cuisines exist in the data.
- A normal search returns ranked cards with dataset facts.
- No location gives 422, and an unknown cuisine gives 400.
- With no Groq key, the response has `notice` set and "At a glance" text (E4.17).
- An empty result returns `loosen_suggestions`.
- Text from the data or the model comes back unchanged, with no HTML escaping or Markdown in the JSON. Escaping is the page's job, through `textContent`.
- The access code: 401 without it when `ACCESS_CODE` is set, 200 with it.
- The page itself: served locally with the security headers, no inline scripts or styles, and no HTML insertion in `app.js`.
- The Vercel entrypoint: `app.py` exposes the same app.

---

## 4. Step 2: Check it locally

1. Install: `pip install -e ".[ui,build,dev]"`.
2. Run the tests: `python -m pytest`.
3. Start the API with the page: `uvicorn app:app --reload --port 8000`, then open <http://localhost:8000>.
4. Try the three demo cases from `scripts/take_screenshots.py`: a normal query, a query that loosens filters, and the no-AI fallback (`$env:GROQ_API_KEY=""` before starting).
5. Optional: install the Vercel CLI (`npm install -g vercel`) and run `vercel dev`. It runs the project the way Vercel does, with the CDN serving `public/`.

---

## 5. Step 3: Deploy

### 5.1 First deployment (dashboard)

1. Push `main` to GitHub (`https://github.com/mm12-intc/zomato-m12`).
2. Sign in at [vercel.com](https://vercel.com), choose **Add New › Project**, and import the repository.
3. Vercel detects FastAPI from `pyproject.toml`. Leave the build command and output directory empty.
4. Under **Environment Variables**, add the variables below for **Production** (and **Preview** if you want preview deployments to call Groq):

   | Name | Value | Notes |
   |---|---|---|
   | `GROQ_API_KEY` | your key | Mark it **Sensitive / Secret** so it can't be read back |
   | `ACCESS_CODE` | a code you choose | If you use the access code (§3.7) |
   | `LLM_TIMEOUT_SECONDS` | `25` | Keeps a slow Groq call inside `maxDuration` |
   | `LLM_MAX_RETRIES` | `1` | Fewer SDK retries for the same reason |

   Every other setting keeps the defaults from `config.py`, which `.env.example` lists. Don't upload `.env`.
5. Choose **Deploy**. When it finishes, open the production URL.

Environment-variable changes only apply to **new** deployments. After changing one, redeploy (Deployments › ⋯ › Redeploy).

### 5.2 Deploying from the command line (alternative)

```bash
npm install -g vercel
vercel login
vercel link                              # connect the folder to the Vercel project
vercel env add GROQ_API_KEY production   # paste the key when asked
vercel deploy --prod
```

### 5.3 Later deployments

Every push to `main` deploys to production. Every push to another branch gets its own preview URL. To roll back, open **Deployments**, choose an earlier production deployment, and promote it.

---

## 6. Step 4: Check the deployment

- [ ] The page loads with the dark design, and the location list is filled.
- [ ] `https://<your-domain>/api/options` shows `"restaurant_count": 12450`.
- [ ] A search for Indiranagar, Italian, Medium returns 5 cards with "Why we picked it" text.
- [ ] The project's **Logs** show a `recommendation {…}` line for that search, with `"model": "openai/gpt-oss-20b"` and `"fallback_reason": null`. No key or extras text appears in the logs.
- [ ] With the access code set, a search from a private browser window asks for the code.
- [ ] The deployment summary shows the function size well under 500 MB.
- [ ] The first search after a quiet period (cold start: loading pandas and the data) takes no more than a few seconds longer than later searches.

---

## 7. Configuration for production

| Setting | Local default | On Vercel | Why |
|---|---|---|---|
| `GROQ_API_KEY` | from `.env` | Vercel secret | Never in the repository |
| `ACCESS_CODE` | not set | set | Public URL (§3.7) |
| `LLM_TIMEOUT_SECONDS` | 60 | 25 | Fit inside `maxDuration` |
| `LLM_MAX_RETRIES` | 2 | 1 | Same |
| `CACHE_TTL_SECONDS` | 600 | 600 | Per instance on Vercel |
| `DATA_DIR`, `PROMPTS_DIR` | `data`, `prompts` | unchanged | Resolved from the project root inside the function |

---

## 8. Limits and known issues

- **Cold starts.** A new instance imports pandas and loads 4 MB of data before answering. Expect a slower first search after a quiet period.
- **Per-instance cache.** Identical searches reuse an answer only when they reach the same warm instance.
- **Groq limits.** The free tier limits requests and tokens per minute and per day. When they run out, visitors get the no-AI results with a notice (E4.17).
- **Function time limit.** A Groq call slower than `maxDuration` ends the request with an error page from Vercel. The timeout and retry settings in §7 keep the normal case well inside it.
- **Data freshness.** The data only changes when you rebuild it locally and redeploy (§3.5).
- **Package versions float.** Vercel installs the newest versions `pyproject.toml` allows at each deployment, so a deployment can get newer pandas or pyarrow than you tested with. The checks in §6 catch breakage. For fully repeatable installs, add a `uv.lock` (Vercel reads it next to `pyproject.toml`).
- **Explanations are checked, not guaranteed.** Picks whose text names a different restaurant are dropped (E3.35), but text that names no restaurant can't be checked.

---

## 9. Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Build fails while installing dependencies | A heavy or Windows-only package in `dependencies` | Keep Streamlit and `datasets` in the optional groups (§3.1) |
| `ModuleNotFoundError: restaurant_recs` | `src/` not on the import path | Check the `sys.path` line in `app.py` (§3.3) |
| `/api/options` returns 500 "Restaurant data not found" | `data/processed/` not committed, or excluded from the bundle | Commit both files (§3.5); keep `data/processed/**` out of `excludeFiles` |
| Every search shows "AI explanations are unavailable" | `GROQ_API_KEY` missing or not redeployed | Set it for the right environment, then redeploy (§5.1); the log line shows `"fallback_reason": "config"` |
| Searches end with a Vercel timeout page | Groq slow, or too many retries | Lower `LLM_TIMEOUT_SECONDS` and `LLM_MAX_RETRIES`, or raise `maxDuration` (max 300 on Hobby) |
| The page loads but has no styles | CSS path wrong | Files in `public/` are served from the site root: link `/app.css`, not `/public/app.css` |
| Bundle too large | Unneeded files included | Extend `excludeFiles` (§3.6); check that Streamlit isn't installed |

---

## 10. Sources

Vercel documentation, checked 25 December 2026:

- [Python runtime](https://vercel.com/docs/functions/runtimes/python): versions, dependency files, `excludeFiles`, and the 500 MB size limit
- [Python version](https://vercel.com/docs/functions/runtimes/python/python-version)
- [FastAPI on Vercel](https://vercel.com/docs/frameworks/backend/fastapi): entrypoint file names, the `app` variable, and serving `public/`
- [Function limitations](https://vercel.com/docs/functions/limitations): bundle size
- [Function duration](https://vercel.com/docs/functions/configuring-functions/duration): `maxDuration` by plan
- [WebSockets](https://vercel.com/docs/functions/websockets)
- [vercel.json](https://vercel.com/docs/project-configuration/vercel-json): `functions`, and the removed `public` property
- [Environment variables](https://vercel.com/docs/environment-variables/managing-environment-variables)
