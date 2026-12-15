"""Print the Gemini models your API key can use, so you can set GEMINI_MODEL in .env.

  python scripts/list_models.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

if not config.GEMINI_API_KEY:
    sys.exit("Set GEMINI_API_KEY in .env first.")

from google import genai  # noqa: E402

client = genai.Client(api_key=config.GEMINI_API_KEY)
for m in client.models.list():
    actions = getattr(m, "supported_actions", None) or []
    if "generateContent" in actions or "embedContent" in actions:
        print(f"{m.name:55s} {', '.join(a for a in actions if a in ('generateContent', 'embedContent'))}")
