"""Retrieval-augmented Q&A over individual crime records.

Index (scripts/build_rag_index.py):
  1. Take a stratified sample of the pipeline table (by year x crime type), so every year and
     crime type is represented. The original notebook used `LIMIT 500` with no ordering, which
     returned only 2020 records.
  2. Describe each record in one sentence, INCLUDING date, weekday, time of day, arrest and
     domestic flags, so questions like "what happens at night?" can be answered.
  3. Embed with gemini-embedding-001 (task_type RETRIEVAL_DOCUMENT, 3,072 dims).
  4. Store in BigQuery as ARRAY<FLOAT64> (de_practice.chicago_crime_embeddings_v2).
     A local NumPy copy is also saved, for offline use / RAG_BACKEND=local.

Retrieval:
  - bigquery: BigQuery VECTOR_SEARCH with COSINE distance (exact brute-force search; at a few
    thousand rows no vector index is needed).
  - local: dot product on L2-normalised vectors (identical ranking to cosine).

Answering: the top-k records go to Gemini, which must answer only from them and cite IDs.
Counting questions ("how many thefts in 2024?") are pointed to the SQL tab: a sample can't count.
"""
from __future__ import annotations

import re

import numpy as np
import pandas as pd

from . import config
from .data import stratified_sample

DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
META_COLS = ["id", "date", "year", "primary_type", "location_description", "community_area",
             "arrest", "is_night", "text"]

RAG_SYSTEM = (
    "You answer questions about Chicago crime records. Use ONLY the records provided. "
    "Cite record IDs in square brackets, e.g. [12345678]. The records are a sample, so never "
    "state totals or rates for the whole city. If the records do not contain the answer, "
    "say so in one sentence. Keep answers under 150 words. Never speculate about individuals."
)

AGGREGATE_HINT = re.compile(r"\b(how many|count|number of|total|percentage|percent|rate|average|trend|"
                            r"most common|top \d+|per year|by year|by month)\b", re.I)


def _time_of_day(h: int) -> str:
    if h <= 4 or h >= 20:
        return "at night"
    if h < 12:
        return "in the morning"
    if h < 17:
        return "in the afternoon"
    return "in the evening"


def record_text(r: pd.Series) -> str:
    area = f" in community area {int(r['community_area'])}" if r.get("community_area", -1) > 0 else ""
    return (f"Record {r['id']}: {str(r['primary_type']).title()} - {str(r['description']).title()} "
            f"at a {str(r['location_description']).title()}{area}, on {DAYS[int(r['day_of_week'])]} "
            f"{r['date']:%d %B %Y} at {r['date']:%H:%M} ({_time_of_day(int(r['hour']))}). "
            f"Arrest made: {'yes' if r['arrest'] else 'no'}. Domestic: {'yes' if r['domestic'] else 'no'}.")


def sample_records(df: pd.DataFrame, n: int) -> pd.DataFrame:
    d = df.assign(_strata=df["year"].astype(str) + "|" + df["primary_type"])
    s = stratified_sample(d, n, "_strata").drop(columns="_strata")
    return s.assign(text=s.apply(record_text, axis=1))


# ------------------------------------------------------------------ index building
def _bq_client():
    from google.cloud import bigquery

    return bigquery.Client(project=config.GCP_PROJECT)


def _bq_table() -> str:
    return f"{config.GCP_PROJECT}.{config.BQ_EMBED_TABLE}"


def write_bigquery(meta: pd.DataFrame, vecs: np.ndarray) -> str:
    from google.cloud import bigquery

    out = meta.rename(columns={"id": "unique_key"}).copy()
    out["unique_key"] = out["unique_key"].astype(str)
    out["community_area"] = out["community_area"].astype("int64")
    out["is_night"] = out["is_night"].astype(bool)
    out["embedding"] = [v.astype(float).tolist() for v in vecs]
    schema = [
        bigquery.SchemaField("unique_key", "STRING"),
        bigquery.SchemaField("date", "TIMESTAMP"),
        bigquery.SchemaField("year", "INT64"),
        bigquery.SchemaField("primary_type", "STRING"),
        bigquery.SchemaField("location_description", "STRING"),
        bigquery.SchemaField("community_area", "INT64"),
        bigquery.SchemaField("arrest", "BOOL"),
        bigquery.SchemaField("is_night", "BOOL"),
        bigquery.SchemaField("text", "STRING"),
        bigquery.SchemaField("embedding", "FLOAT64", mode="REPEATED"),
    ]
    job = _bq_client().load_table_from_dataframe(
        out, _bq_table(), location=config.BQ_LOCATION,
        job_config=bigquery.LoadJobConfig(schema=schema, write_disposition="WRITE_TRUNCATE"))
    job.result()
    return _bq_table()


def build_index(df: pd.DataFrame, llm, n: int = 2000, backend: str | None = None) -> int:
    backend = backend or config.RAG_BACKEND
    sample = sample_records(df, n)
    vecs = llm.embed(sample["text"].tolist(), task="RETRIEVAL_DOCUMENT")
    meta = sample[META_COLS].reset_index(drop=True)
    config.DATA_DIR.mkdir(exist_ok=True)
    np.save(config.RAG_VECTORS, vecs)          # local copy always kept
    meta.to_parquet(config.RAG_META, index=False)
    if backend == "bigquery":
        write_bigquery(meta, vecs)
    return len(meta)


# ------------------------------------------------------------------ retrieval
def index_ready(backend: str | None = None) -> bool:
    backend = backend or config.RAG_BACKEND
    if backend == "local":
        return config.RAG_VECTORS.exists() and config.RAG_META.exists()
    return True   # BigQuery table existence is checked at query time


def load_index():
    return np.load(config.RAG_VECTORS), pd.read_parquet(config.RAG_META)


def vector_search_sql(k: int) -> str:
    k = int(k)
    return f"""
        SELECT base.unique_key AS id, base.text, base.primary_type, base.location_description,
               base.community_area, base.arrest, base.date, distance
        FROM VECTOR_SEARCH(
            TABLE `{_bq_table()}`, 'embedding',
            (SELECT @query_embedding AS embedding),
            top_k => {k}, distance_type => 'COSINE')
        ORDER BY distance
    """


def retrieve_bigquery(q_vec: np.ndarray, k: int = 8) -> pd.DataFrame:
    from google.cloud import bigquery

    cfg = bigquery.QueryJobConfig(query_parameters=[
        bigquery.ArrayQueryParameter("query_embedding", "FLOAT64", q_vec.astype(float).tolist())])
    hits = _bq_client().query(vector_search_sql(k), job_config=cfg, location=config.BQ_LOCATION).to_dataframe()
    return hits.assign(similarity=(1 - hits["distance"]).round(4)).drop(columns="distance")


def retrieve_local(q_vec: np.ndarray, vecs: np.ndarray, meta: pd.DataFrame, k: int = 8) -> pd.DataFrame:
    sims = vecs @ q_vec
    top = np.argsort(-sims)[:k]
    return meta.iloc[top].assign(similarity=sims[top].round(4)).reset_index(drop=True)


def retrieve(question: str, llm, k: int = 8, backend: str | None = None,
             vecs: np.ndarray | None = None, meta: pd.DataFrame | None = None) -> pd.DataFrame:
    backend = backend or config.RAG_BACKEND
    q = llm.embed([question], task="RETRIEVAL_QUERY")[0]
    if backend == "bigquery":
        return retrieve_bigquery(q, k)
    if vecs is None:
        vecs, meta = load_index()
    return retrieve_local(q, vecs, meta, k)


def looks_aggregate(question: str) -> bool:
    return bool(AGGREGATE_HINT.search(question))


def answer(question: str, llm, k: int = 8, backend: str | None = None,
           vecs=None, meta=None) -> tuple[str, pd.DataFrame]:
    hits = retrieve(question, llm, k, backend, vecs, meta)
    context = "\n".join(hits["text"])
    prompt = f"Records:\n{context}\n\nQuestion: {question}\nAnswer:"
    return llm.generate(prompt, system=RAG_SYSTEM, temperature=0.2, max_tokens=400), hits
