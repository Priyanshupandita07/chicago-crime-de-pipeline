"""Embed a stratified sample of pipeline records with Gemini and store the vectors.

  python scripts/build_rag_index.py --n 2000                 # BigQuery (default) + local copy
  python scripts/build_rag_index.py --n 2000 --backend local # local NumPy file only

Writes de_practice.chicago_crime_embeddings_v2 (your original chicago_crime_embeddings table is
left untouched). 2,000 records = 20 batched embedding calls; about a minute on the free tier.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config, data, rag  # noqa: E402
from src.llm import LLM  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--backend", choices=["bigquery", "local"], default=config.RAG_BACKEND)
    a = p.parse_args()
    llm = LLM()
    if not llm.available():
        sys.exit("Set GEMINI_API_KEY in .env first.")
    df = data.load_clean()
    n = rag.build_index(df, llm, n=a.n, backend=a.backend)
    meta = rag.load_index()[1]
    print(f"Indexed {n:,} records ({a.backend}); years covered: "
          f"{sorted(meta['year'].unique().tolist())}; crime types: {meta['primary_type'].nunique()}")
    if a.backend == "bigquery":
        print(f"Vectors stored in {config.GCP_PROJECT}.{config.BQ_EMBED_TABLE}")


if __name__ == "__main__":
    main()
