# Restaurant Recommendations (Zomato + Claude)

An AI-powered restaurant recommender. It filters the Zomato Bangalore dataset to match your preferences, then uses Claude to rank the best options and explain why each one fits.

Design documents are in [Documents/](Documents/): the [problem statement](Documents/ProblemStatement.md), [architecture](Documents/architecture.md), [implementation plan](Documents/implementation-plan.md) and [edge cases](Documents/edge-case.md).

> **Status:** Phase 0 (project setup) is done. The data pipeline, recommender and UI come in later phases.

## Setup

### 1. Install Python 3.11 or newer

Windows: install from [python.org](https://www.python.org/downloads/) or run `winget install Python.Python.3.12`. Then open a new terminal and check:

```powershell
py -3.12 --version
```

### 2. Create a virtual environment and install

Windows (PowerShell). Create the environment at a **short path outside OneDrive**. Inside a long OneDrive path, the install fails because some `anthropic` package files go over Windows' 260-character path limit.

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

### 3. Connect to Claude

Use one of these:

- **Sign in (recommended):** install the [`ant` CLI](https://github.com/anthropics/anthropic-cli/releases) (on Windows, use the release zip or `go install github.com/anthropics/anthropic-cli/v2/cmd/ant@latest`), then run `ant auth login` and approve in the browser. No API key is needed.
- **API key:** create a key at [platform.claude.com](https://platform.claude.com/keys/api-keys) and set it in your shell. Don't put it in `.env` or commit it.

  ```powershell
  $env:ANTHROPIC_API_KEY = "sk-ant-..."     # this terminal only
  ```

If `ANTHROPIC_API_KEY` is set, it takes priority over an `ant` sign-in.

### 4. Optional settings

Copy `.env.example` to `.env` to change the model, effort level, budget tiers or folders. Every setting has a default, so `.env` is optional.

### 5. Check that it works

```powershell
pytest
ruff check .
python scripts/smoke_test.py
```

The smoke test sends one short message to Claude and prints the reply. If it fails, it says why (credentials, model name, network).

## Corporate networks

- **Proxy:** `pip`, Hugging Face downloads and the Claude SDK all use the `HTTPS_PROXY` / `https_proxy` environment variable. Set it if your network needs a proxy.
- **SSL errors** (`CERTIFICATE_VERIFY_FAILED`): your network may inspect HTTPS traffic. Ask IT for the company CA bundle and set `SSL_CERT_FILE` and `REQUESTS_CA_BUNDLE` to its path.

## OneDrive

If the project lives in a OneDrive folder, sync can lock large generated files. Keep the virtual environment outside OneDrive (step 2), and if downloads or the data build fail with "file in use" errors, set `HF_HOME` (Hugging Face cache) and `DATA_DIR` (in `.env`) to a folder outside OneDrive, such as `C:\dev\restaurant-data`.

## Project layout

```text
├── Documents/            design documents
├── src/restaurant_recs/  application package
│   ├── config.py         settings (env vars and .env)
│   ├── ingestion/        dataset build (Phase 1)
│   └── ui/               Streamlit app (Phase 4)
├── scripts/              one-off scripts (smoke test)
├── tests/                pytest tests
├── prompts/              versioned LLM prompts (Phase 3)
├── evals/                scenario evaluations (Phase 5)
└── data/                 raw/ and processed/ data (git-ignored, Phase 1)
```
