"""Vercel entrypoint: the FastAPI app in restaurant_recs.web.api (Documents/deployment.md).

Vercel looks for a variable named `app` in a root file called app.py. Locally:
    uvicorn app:app --reload --port 8000
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))  # works without `pip install -e .`

from restaurant_recs.web.api import app  # noqa: E402

__all__ = ["app"]
