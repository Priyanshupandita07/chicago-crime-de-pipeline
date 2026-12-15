"""Central settings. Everything can be overridden with environment variables (see .env.example)."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional
    pass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"

RAW_PATH = DATA_DIR / "crimes_raw.parquet"        # written by scripts/fetch_data.py
CLEAN_PATH = DATA_DIR / "crimes_clean.parquet"    # written by scripts/prepare_data.py
DUCKDB_PATH = DATA_DIR / "crimes.duckdb"          # read-only database the SQL tab queries
QUALITY_PATH = DATA_DIR / "quality_report.json"
RAG_VECTORS = DATA_DIR / "rag_vectors.npy"
RAG_META = DATA_DIR / "rag_records.parquet"
MODEL_PATH = MODEL_DIR / "arrest_model.joblib"
METRICS_PATH = MODEL_DIR / "arrest_metrics.json"

# Your GCP / BigQuery setup (from chicago_pipeline.py)
GCP_PROJECT = os.getenv("GCP_PROJECT", "project-72181980-533d-4978-aa7")
BQ_CLEAN_TABLE = os.getenv("BQ_CLEAN_TABLE", "de_practice.chicago_crime_clean")          # pipeline output
BQ_EMBED_TABLE = os.getenv("BQ_EMBED_TABLE", "de_practice.chicago_crime_embeddings_v2")  # RAG vectors
BQ_LOCATION = os.getenv("BQ_LOCATION", "asia-south1")
RAG_BACKEND = os.getenv("RAG_BACKEND", "bigquery")   # "bigquery" (VECTOR_SEARCH) or "local" (NumPy file)

# LLM settings
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gemini")          # "gemini" or "openai"
def _secret(name: str):
    """Env var first, then .streamlit/secrets.toml (how the original app.py stored the key)."""
    if os.getenv(name):
        return os.getenv(name)
    try:
        import streamlit as st

        return st.secrets.get(name)
    except Exception:
        return None


GEMINI_API_KEY = _secret("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")  # same model your original app.py used
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")
OPENAI_API_KEY = _secret("OPENAI_API_KEY")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
OPENAI_EMBED_MODEL = os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small")
LLM_MIN_INTERVAL_S = float(os.getenv("LLM_MIN_INTERVAL_S", "0.7"))  # free-tier throttle
EMBED_PER_MINUTE = int(os.getenv("EMBED_PER_MINUTE", "90"))         # free tier allows 100 texts/min

# Analysis settings
RANDOM_STATE = 42
SQL_MAX_ROWS = 500
MIN_GROUP_SIZE = 30   # groups smaller than this are flagged as too small to trust
