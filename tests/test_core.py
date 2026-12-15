"""Run with:  pytest -q"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, explain, rag, sql_guard  # noqa: E402
from tests.make_fixture import as_pipeline_output, make  # noqa: E402


@pytest.fixture(scope="module")
def df():
    clean, _ = data.clean(make(20_000, seed=1))
    return data.add_features(clean)


@pytest.fixture(scope="module")
def con(df, tmp_path_factory):
    path = tmp_path_factory.mktemp("db") / "t.duckdb"
    c = duckdb.connect(str(path))
    c.register("src", df.drop(columns=["week"]))
    c.execute("CREATE TABLE crimes AS SELECT * FROM src")
    c.close()
    ro = sql_guard.connect_read_only(path)
    yield ro
    ro.close()


# ----------------------------------------------------------------- data quality
def test_cleaning_removes_duplicates_and_null_gps():
    raw = make(5_000, seed=2)
    report = data.quality_report(raw)
    assert report["duplicate_ids"] > 0
    clean, log = data.clean(raw)
    assert clean["id"].is_unique
    assert clean[["latitude", "longitude"]].notna().all().all()
    assert clean["location_description"].notna().all()
    assert {s["step"] for s in log} >= {"Drop duplicate IDs", "Drop rows with null GPS coordinates"}


# ----------------------------------------------------------------- SQL safety
@pytest.mark.parametrize("bad", [
    "DROP TABLE crimes",
    "DELETE FROM crimes",
    "UPDATE crimes SET arrest = true",
    "INSERT INTO crimes SELECT * FROM crimes",
    "CREATE TABLE x AS SELECT 1",
    "SELECT 1; DROP TABLE crimes",
    "SELECT * FROM read_csv('/etc/passwd')",
    "SELECT * FROM read_parquet('secrets.parquet')",
    "COPY crimes TO 'out.csv'",
    "ATTACH 'other.db'",
    "PRAGMA database_list",
    "SET enable_external_access = true",
    "SELECT * FROM information_schema.tables",
    "SELECT * FROM users",
    "INSTALL httpfs",
])
def test_rejects_unsafe(bad):
    with pytest.raises(sql_guard.UnsafeSQL):
        sql_guard.validate(bad)


def test_accepts_select_and_cte_and_adds_limit():
    s = sql_guard.validate("SELECT primary_type, COUNT(*) c FROM crimes GROUP BY 1")
    assert "LIMIT 500" in s
    s2 = sql_guard.validate("WITH t AS (SELECT * FROM crimes WHERE arrest) SELECT COUNT(*) FROM t LIMIT 10")
    assert "LIMIT 10" in s2
    s3 = sql_guard.validate("SELECT * FROM crimes LIMIT 100000")
    assert "LIMIT 500" in s3


def test_read_only_connection_blocks_writes_even_if_validator_bypassed(con):
    with pytest.raises(duckdb.Error):
        con.execute("DELETE FROM crimes")


def test_rule_based_fallback_answers(con):
    a = sql_guard.answer("What is the arrest rate by district in 2024?", llm=None, con=con)
    assert a.source == "rule-based" and "district" in a.result.columns and len(a.result) > 0
    b = sql_guard.answer("most common crime types at night", llm=None, con=con)
    assert len(b.result) > 0


class FakeLLM:
    """Deterministic stand-in for Gemini: hashed bag-of-words embeddings + canned generation."""

    def __init__(self, sql_reply="DROP TABLE crimes", text_reply="- ok"):
        self.sql_reply, self.text_reply = sql_reply, text_reply

    def available(self):
        return True

    def generate(self, prompt, system="", **kw):
        return self.sql_reply if "SQL" in system else self.text_reply

    def embed(self, texts, task="", batch=100):
        v = np.zeros((len(texts), 256), np.float32)
        for i, t in enumerate(texts):
            for w in t.lower().split():
                v[i, hash(w) % 256] += 1
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)


def test_malicious_llm_sql_falls_back(con):
    a = sql_guard.answer("arrest rate by district", llm=FakeLLM("DROP TABLE crimes"), con=con)
    assert a.source == "rule-based" and "rejected" in a.note


def test_good_llm_sql_is_used(con):
    a = sql_guard.answer("count", llm=FakeLLM("```sql\nSELECT COUNT(*) AS n FROM crimes\n```"), con=con)
    assert a.source == "llm" and a.result["n"].iloc[0] > 0


# ----------------------------------------------------------------- explanation controls
def test_explanation_rejects_invented_numbers():
    facts = {"model_mape_pct": 8.4, "seasonal_naive_mape_pct": 11.2}
    ok, _ = explain.numbers_grounded("- Error was 8.4% vs 11.2%.", facts)
    assert ok
    ok, bad = explain.numbers_grounded("- Error was 8.4%, saving 37 officers.", facts)
    assert not ok and "37" in bad


def test_explain_falls_back_when_llm_invents():
    facts = {"metrics": {"backtest_months": 6, "model_mape_pct": 8.4, "seasonal_naive_mape_pct": 11.2,
                         "beats_baseline": True, "residuals_look_random": True},
             "next_months": [{"forecast": 20000, "lower_95": 18000, "upper_95": 22000}]}
    text, src = explain.explain("forecast", facts, llm=FakeLLM(text_reply="- Crime will fall 42%."))
    assert src == "rule-based" and "8.4" in text


# ----------------------------------------------------------------- RAG plumbing
def test_rag_local_index_and_retrieval(df, tmp_path, monkeypatch):
    from src import config
    monkeypatch.setattr(config, "RAG_VECTORS", tmp_path / "v.npy")
    monkeypatch.setattr(config, "RAG_META", tmp_path / "m.parquet")
    llm = FakeLLM(text_reply="Answer [123]")
    n = rag.build_index(df, llm, n=500, backend="local")
    vecs, meta = rag.load_index()
    assert n == len(meta) >= 400
    assert meta["year"].nunique() == df["year"].nunique()          # every year represented
    t = meta["text"].iloc[0]
    assert "Arrest made:" in t and ("night" in t or "morning" in t or "afternoon" in t or "evening" in t)
    target = meta.iloc[17]
    hits = rag.retrieve(target["text"], llm, k=5, backend="local", vecs=vecs, meta=meta)
    assert hits["id"].iloc[0] == target["id"] and hits["similarity"].iloc[0] > 0.99
    text, hits = rag.answer("describe a narcotics arrest", llm, backend="local", vecs=vecs, meta=meta)
    assert text == "Answer [123]" and len(hits) == 8
    assert rag.looks_aggregate("how many thefts in 2024?")
    assert not rag.looks_aggregate("describe a robbery on a CTA train")


def test_vector_search_sql_is_well_formed():
    import sqlglot
    sql = rag.vector_search_sql(8)
    assert "VECTOR_SEARCH" in sql and "distance_type => 'COSINE'" in sql and "top_k => 8" in sql
    sqlglot.parse_one(sql.replace("@query_embedding", "[0.1, 0.2]"), read="bigquery")


# ----------------------------------------------------------------- pipeline table compatibility
def _load_via_parquet(frame, tmp_path):
    path = tmp_path / "p.parquet"
    frame.to_parquet(path, index=False)
    raw = data.load_raw(path)
    clean, log = data.clean(raw)
    return data.add_features(clean), log


def test_pipeline_output_loads_without_changes(tmp_path):
    raw = make(8_000, seed=3).drop_duplicates("id")
    pipe = as_pipeline_output(raw)
    df, log = _load_via_parquet(pipe, tmp_path)
    assert len(df) == len(pipe)                                  # nothing dropped: pipeline already cleaned
    assert all(step["rows_affected"] == 0 for step in log)
    assert df["date"].dt.tz is None
    assert (df["is_night"] == pipe["is_night"].astype(int).values).all()   # same night definition
    assert (df["hour"] == pipe["hour"].values).all()                         # no timezone shift
    assert data.has_spatial(df)


def test_old_pipeline_table_without_location_columns(tmp_path):
    from src import model
    pipe = as_pipeline_output(make(8_000, seed=4).drop_duplicates("id"), spatial=False)
    df, _ = _load_via_parquet(pipe, tmp_path)
    assert not data.has_spatial(df)
    cats, _ = model.feature_lists(df)
    assert "district" not in cats
