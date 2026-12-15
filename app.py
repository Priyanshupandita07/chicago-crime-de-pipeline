"""Chicago Crime Intelligence Assistant - Streamlit app.

  streamlit run app.py
"""
from __future__ import annotations

import json

import altair as alt
import pandas as pd
import streamlit as st

from src import anomaly, config, data, explain, forecasting, model, rag, sql_guard, stats_analysis
from src.llm import LLM, LLMError

st.set_page_config(page_title="Chicago Crime Intelligence Assistant", layout="wide")

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
GOOD, WARN = "#0aac23", "#fbb315"


# ------------------------------------------------------------------ cached loaders
@st.cache_resource
def get_llm() -> LLM:
    return LLM()


@st.cache_data(show_spinner="Loading data ...")
def load_df() -> pd.DataFrame:
    return data.load_clean()


@st.cache_data
def load_quality() -> dict:
    return json.loads(config.QUALITY_PATH.read_text())


@st.cache_data(show_spinner="Running statistical tests ...")
def run_stats(_df: pd.DataFrame, key: str) -> dict:
    return {
        "by_type": stats_analysis.arrest_rate_by(_df, "primary_type"),
        "chi": stats_analysis.chi_square_night_vs_arrest(_df),
        "z": stats_analysis.ztest_weekend_vs_weekday(_df),
        "kw": stats_analysis.kruskal_daily_counts_by_weekday(_df),
        "logit": stats_analysis.logistic_regression(_df),
    }


@st.cache_data(show_spinner="Fitting forecast ...")
def run_forecast(_df: pd.DataFrame, key: str, crime_type: str | None, horizon: int) -> dict:
    return forecasting.forecast(forecasting.monthly_series(_df, crime_type), horizon=horizon)


@st.cache_data(show_spinner="Scoring areas ...")
def run_risk(_df: pd.DataFrame, key: str) -> dict | None:
    if not data.has_spatial(_df):
        return None
    wc = anomaly.weekly_counts(_df)
    return {"risk": anomaly.risk_index(_df), "robust": anomaly.robust_z_anomalies(wc),
            "iso": anomaly.isolation_forest_anomalies(wc),
            "sens": anomaly.index_weight_sensitivity(_df, n_draws=100)}


@st.cache_resource
def load_model():
    return model.load()


@st.cache_resource
def load_rag():
    """Local vectors (only used when RAG_BACKEND=local)."""
    if config.RAG_BACKEND == "local" and rag.index_ready("local"):
        return rag.load_index()
    return None, None


def explain_block(kind: str, facts: dict, key: str):
    if st.button("Explain these results in plain English", key=f"explain_{key}"):
        with st.spinner("Writing explanation ..."):
            text, source = explain.explain(kind, facts, get_llm())
        st.info(text)
        st.caption("Source: " + ("Gemini, numbers checked against the results" if source == "llm"
                                 else "rule-based template (no API key, or the AI answer failed the number check)"))


# ------------------------------------------------------------------ guard: data present?
if not config.CLEAN_PATH.exists():
    st.error("No prepared data yet. Run:\n\n"
             "`python scripts/fetch_data.py` then `python scripts/prepare_data.py`")
    st.stop()

df = load_df()
key = f"{len(df)}-{df['date'].max()}"
llm = get_llm()

with st.sidebar:
    st.header("Chicago Crime Intelligence")
    st.metric("Records", f"{len(df):,}")
    st.caption(f"{df['date'].min():%d %b %Y} to {df['date'].max():%d %b %Y}")
    if llm.available():
        st.success(f"AI: {llm.provider} ({llm.model_name})")
    else:
        st.warning("AI: no API key, using rule-based fallbacks. Add GEMINI_API_KEY to .env")
    st.caption(f"Source: {config.BQ_CLEAN_TABLE} (output of chicago_pipeline.py)")

tabs = st.tabs(["Data quality", "Statistics", "Forecast", "Arrest model",
                "Anomalies & risk index", "Ask the data (SQL)", "Ask the records (RAG)"])

# ------------------------------------------------------------------ 1. Data quality
with tabs[0]:
    q = load_quality()
    c1, c2, c3 = st.columns(3)
    c1.metric("Raw rows", f"{q['rows']:,}")
    c2.metric("Rows after cleaning", f"{q['rows_after_cleaning']:,}")
    c3.metric("Rows removed", f"{q['rows'] - q['rows_after_cleaning']:,}")
    st.subheader("Validation checks")
    checks = pd.DataFrame(q["checks"])
    checks["status"] = checks["passed"].map({True: "✅ Pass", False: "⚠️ Check"})
    st.dataframe(checks[["status", "check", "detail"]], hide_index=True, width="stretch")
    st.subheader("Cleaning steps")
    st.dataframe(pd.DataFrame(q["cleaning_log"]), hide_index=True, width="stretch")
    st.subheader("Missing values by column (raw data)")
    miss = pd.DataFrame({"column": list(q["missing_pct_by_column"]),
                         "missing_pct": list(q["missing_pct_by_column"].values())})
    st.altair_chart(alt.Chart(miss).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
        x=alt.X("missing_pct:Q", title="% missing"), y=alt.Y("column:N", sort="-x", title=None),
        tooltip=["column", alt.Tooltip("missing_pct:Q", format=".2f")]), width="stretch")

# ------------------------------------------------------------------ 2. Statistics
with tabs[1]:
    s = run_stats(df, key)
    st.subheader("Arrest rate by crime type (95% confidence interval)")
    bt = s["by_type"][s["by_type"]["enough_data"]].head(15)
    base = alt.Chart(bt).encode(y=alt.Y("primary_type:N", sort="-x", title=None))
    chart = base.mark_rule(color=GRAY).encode(x=alt.X("ci_low:Q", axis=alt.Axis(format="%"), title="Arrest rate"),
                                              x2="ci_high:Q") + \
        base.mark_circle(size=90, color=BLUE).encode(
            x="arrest_rate:Q",
            tooltip=["primary_type", alt.Tooltip("arrest_rate:Q", format=".1%"),
                     alt.Tooltip("ci_low:Q", format=".1%"), alt.Tooltip("ci_high:Q", format=".1%"),
                     alt.Tooltip("n:Q", format=",")])
    st.altair_chart(chart, width="stretch")
    st.caption(f"Crime types with fewer than {config.MIN_GROUP_SIZE} records are hidden (too small to trust).")

    c1, c2, c3 = st.columns(3)
    for col, t in zip([c1, c2, c3], [s["chi"], s["z"], s["kw"]]):
        with col:
            st.markdown(f"**{t['test']}**")
            st.metric("p-value", f"{t['p_value']:.4f}",
                      "significant" if t["significant_at_5pct"] else "not significant",
                      delta_color="off")
            st.json({k: v for k, v in t.items() if k not in ("test", "p_value", "median_by_weekday")},
                    expanded=False)

    st.subheader("Logistic regression (Statsmodels): odds of arrest")
    lg = s["logit"]
    st.caption(f"n = {lg['n']:,} · pseudo R² = {lg['pseudo_r2']} · reference crime type: {lg['reference_crime_type']}. "
               "Odds ratio > 1 means more likely to end in arrest, holding the other factors fixed.")
    st.dataframe(lg["table"], hide_index=True, width="stretch")

    top = lg["table"].assign(dist=(lg["table"]["odds_ratio"] - 1).abs()).sort_values("dist", ascending=False)
    facts = {"chi_square": s["chi"], "weekend_test": s["z"],
             "reference_crime_type": lg["reference_crime_type"],
             "top_odds_ratios": top.head(3)[["term", "odds_ratio", "p_value"]].round(3).to_dict("records")}
    explain_block("statistics", facts, "stats")

# ------------------------------------------------------------------ 3. Forecast
with tabs[2]:
    c1, c2 = st.columns([2, 1])
    types = ["All crimes"] + df["primary_type"].value_counts().head(10).index.tolist()
    choice = c1.selectbox("Series", types)
    horizon = c2.slider("Months ahead", 3, 12, 6)
    try:
        f = run_forecast(df, key, None if choice == "All crimes" else choice, horizon)
    except ValueError as e:
        st.warning(str(e))
        f = None
    if f is not None:
        hist = f["history"].rename("value").reset_index().rename(columns={"date": "month", "index": "month"})
        hist.columns = ["month", "value"]
        fc = f["forecast"].reset_index().rename(columns={"index": "month"})
        fc.columns = ["month", "forecast", "lower_95", "upper_95"]
        band = alt.Chart(fc).mark_area(color=ORANGE, opacity=0.18).encode(
            x="month:T", y="lower_95:Q", y2="upper_95:Q")
        hline = alt.Chart(hist).mark_line(color=BLUE, strokeWidth=2).encode(
            x=alt.X("month:T", title=None), y=alt.Y("value:Q", title="Crimes per month"),
            tooltip=[alt.Tooltip("month:T", format="%b %Y"), alt.Tooltip("value:Q", format=",")])
        fline = alt.Chart(fc).mark_line(color=ORANGE, strokeWidth=2, strokeDash=[5, 3], point=True).encode(
            x="month:T", y="forecast:Q",
            tooltip=[alt.Tooltip("month:T", format="%b %Y"), alt.Tooltip("forecast:Q", format=",.0f"),
                     alt.Tooltip("lower_95:Q", format=",.0f"), alt.Tooltip("upper_95:Q", format=",.0f")])
        st.altair_chart(band + hline + fline, width="stretch")
        st.caption("Blue: actual. Orange dashed: forecast. Shaded: 95% prediction interval.")
        m = f["metrics"]
        c = st.columns(4)
        c[0].metric("Backtest error (MAPE)", f"{m['model_mape_pct']}%")
        c[1].metric("Same-month-last-year error", f"{m['seasonal_naive_mape_pct']}%")
        c[2].metric("Beats baseline?", "Yes" if m["beats_baseline"] else "No")
        c[3].metric("Ljung-Box p (residuals)", m["ljung_box_p_value"])
        with st.expander("Backtest table"):
            st.dataframe(f["backtest"].round(0), width="stretch")
        explain_block("forecast", {"series": choice, "metrics": m,
                                   "next_months": fc.head(3).assign(month=fc["month"].dt.strftime("%b %Y"))
                                   .round({"forecast": 0, "lower_95": 0, "upper_95": 0}).to_dict("records")}, "fc")

# ------------------------------------------------------------------ 4. Arrest model
with tabs[3]:
    mdl, met = load_model()
    if mdl is None:
        st.warning("Model not trained yet. Run `python scripts/train_model.py`.")
    else:
        st.caption(f"Trained on {met['train_rows']:,} records, tested on {met['test_rows']:,} records from "
                   f"{met['test_period_start']} to {met['test_period_end']} (time-based split, no future leakage).")
        comp = pd.DataFrame([
            {"model": "Random guess", "roc_auc": 0.5, "pr_auc": met["pr_auc_random_baseline"]},
            {"model": "Logistic regression", **met["logistic_regression"]},
            {"model": "Gradient boosting (Optuna-tuned)", **met["gradient_boosting_tuned"]},
        ])
        st.dataframe(comp, hide_index=True, width="stretch")
        s_ = met["stability"]
        c = st.columns(3)
        c[0].metric("ROC-AUC over 5 retrains", f"{s_['roc_auc_mean']} ± {s_['roc_auc_std']}")
        c[1].metric("PR-AUC over 5 retrains", f"{s_['pr_auc_mean']} ± {s_['pr_auc_std']}")
        c[2].metric("Optuna trials", met["optuna"]["n_trials"])

        left, right = st.columns(2)
        with left:
            st.markdown("**What drives the prediction (permutation importance)**")
            imp = pd.DataFrame(met["permutation_importance"])
            st.altair_chart(alt.Chart(imp).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
                x=alt.X("importance:Q", title="Drop in PR-AUC when shuffled"),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", alt.Tooltip("importance:Q", format=".4f"), alt.Tooltip("std:Q", format=".4f")]),
                width="stretch")
        with right:
            st.markdown("**Calibration: predicted vs actual arrest rate by decile**")
            cal = pd.DataFrame(met["calibration_by_decile"])
            mx = float(max(cal["predicted"].max(), cal["actual"].max()))
            diag = alt.Chart(pd.DataFrame({"x": [0, mx], "y": [0, mx]})).mark_line(
                color=GRAY, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
            pts = alt.Chart(cal).mark_line(color=BLUE, point=alt.OverlayMarkDef(size=70)).encode(
                x=alt.X("predicted:Q", axis=alt.Axis(format="%"), title="Predicted"),
                y=alt.Y("actual:Q", axis=alt.Axis(format="%"), title="Actual"),
                tooltip=[alt.Tooltip("predicted:Q", format=".1%"), alt.Tooltip("actual:Q", format=".1%")])
            st.altair_chart(diag + pts, width="stretch")

        st.markdown("**What-if: arrest likelihood for a new report**")
        c = st.columns(4)
        pt = c[0].selectbox("Crime type", df["primary_type"].value_counts().head(20).index)
        loc = c[1].selectbox("Location", df["location_description"].value_counts().head(25).index)
        hr = c[2].slider("Hour", 0, 23, 22)
        dom = c[3].checkbox("Domestic")
        dist = int(df["district"].mode()[0])
        p = model.predict_one(mdl, met, primary_type=pt, location_description=loc, district=dist, hour=hr,
                              month=int(df["month"].mode()[0]), day_of_week=5, is_weekend=1,
                              is_night=int(hr >= 20 or hr <= 4), is_domestic=int(dom))
        st.metric("Predicted arrest likelihood", f"{p:.1%}")
        explain_block("model", met, "model")

# ------------------------------------------------------------------ 5. Anomalies & risk
r = run_risk(df, key)
if r is None:
    with tabs[4]:
        st.warning("Your pipeline table has no `community_area` column yet. Re-run the updated "
                   "`chicago_pipeline.py` (it now extracts district, ward and community_area), then "
                   "`python scripts/fetch_data.py` and `python scripts/prepare_data.py`.")
else:
    with tabs[4]:
        st.subheader("Composite risk index by community area (0-100)")
        st.caption("Weights: " + ", ".join(f"{k.replace('_', ' ')} {int(v * 100)}%" for k, v in anomaly.RISK_WEIGHTS.items())
                   + f". Areas with fewer than {config.MIN_GROUP_SIZE} crimes in the last 12 weeks are not scored.")
        risk = r["risk"]
        scored = risk.dropna(subset=["risk_index"]).head(15)
        st.altair_chart(alt.Chart(scored).mark_bar(color=BLUE, cornerRadiusEnd=4).encode(
            x=alt.X("risk_index:Q", title="Risk index"), y=alt.Y("community_area:N", sort="-x", title="Community area"),
            tooltip=["community_area", "risk_index", "n_recent", alt.Tooltip("trend:Q", format="+.0%"),
                     alt.Tooltip("violent_share:Q", format=".0%"), alt.Tooltip("arrest_rate:Q", format=".0%")]),
            width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Is the top 10 stable if the weights change?** (100 random weightings)")
            st.dataframe(r["sens"].head(12), hide_index=True, width="stretch")
        with c2:
            st.markdown("**Unusual weekly spikes, last 4 weeks** (robust z-score ≥ 3.5)")
            an = r["robust"][r["robust"]["is_anomaly"]][["community_area", "week", "n", "median", "robust_z"]]
            an = an.assign(week=an["week"].dt.date.astype(str), robust_z=an["robust_z"].round(1))
            st.dataframe(an if len(an) else pd.DataFrame({"result": ["No spikes found"]}),
                         hide_index=True, width="stretch")
            st.caption("Cross-check: Isolation Forest flagged "
                       f"{int(r['iso']['if_flag'].sum())} area-weeks across the whole history.")
        explain_block("risk", {
            "top_areas": scored.head(3)[["community_area", "risk_index", "n_recent"]].round(2).to_dict("records"),
            "anomalies": an.head(3).to_dict("records")}, "risk")

# ------------------------------------------------------------------ 6. SQL
with tabs[5]:
    st.caption("Ask a question; it is turned into SQL, safety-checked (single read-only SELECT on `crimes`, "
               f"max {config.SQL_MAX_ROWS} rows) and run on a read-only DuckDB copy of the data.")
    q = st.text_input("Question", "What is the arrest rate by crime type in 2025?")
    if st.button("Run", key="sql_run") and q:
        try:
            with sql_guard.connect_read_only() as con:
                res = sql_guard.answer(q, llm, con)
            st.code(res.sql, language="sql")
            st.caption(f"Query written by: {res.source}" + (f" — {res.note}" if res.note else ""))
            st.dataframe(res.result, hide_index=True, width="stretch")
        except (ValueError, sql_guard.UnsafeSQL) as e:
            st.warning(str(e))
    with st.expander("Write your own SQL"):
        raw = st.text_area("SQL", "SELECT primary_type, COUNT(*) AS crimes FROM crimes GROUP BY 1 ORDER BY 2 DESC")
        if st.button("Run SQL"):
            try:
                safe, out = sql_guard.run(raw)
                st.code(safe, language="sql")
                st.dataframe(out, hide_index=True, width="stretch")
            except sql_guard.UnsafeSQL as e:
                st.error(f"Blocked: {e}")

# ------------------------------------------------------------------ 7. RAG
with tabs[6]:
    vecs, meta = load_rag()
    if not llm.available():
        st.warning("Needs GEMINI_API_KEY in .env.")
    elif config.RAG_BACKEND == "local" and vecs is None:
        st.warning("No vector index yet. Run `python scripts/build_rag_index.py`.")
    else:
        where = (f"BigQuery VECTOR_SEARCH on `{config.BQ_EMBED_TABLE}`" if config.RAG_BACKEND == "bigquery"
                 else f"a local index of {len(meta):,} records")
        st.caption(f"Finds the records closest in meaning to your question ({where}, cosine distance), "
                   "then Gemini answers using only those records and cites their IDs.")
        q = st.text_input("Question about specific incidents",
                          "Describe gun crimes in residential areas at night - were arrests made?")
        if st.button("Ask", key="rag_ask") and q:
            if rag.looks_aggregate(q):
                st.info("This sounds like a counting question. The records here are a sample, so the "
                        "**Ask the data (SQL)** tab will give the exact answer.")
            try:
                with st.spinner("Searching records ..."):
                    ans, hits = rag.answer(q, llm, vecs=vecs, meta=meta)
                st.markdown(ans)
                with st.expander("Records used"):
                    st.dataframe(hits[["id", "similarity", "text"]], hide_index=True, width="stretch")
            except LLMError as e:
                st.error(f"Gemini call failed: {e}")
            except Exception as e:  # BigQuery auth / missing table
                st.error(f"Vector search failed: {e}. Did you run `python scripts/build_rag_index.py` "
                         "and `gcloud auth application-default login`?")
