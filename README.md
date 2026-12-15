# 🚔 Chicago Crime Analytics Pipeline + Intelligence App

An end-to-end project on Google Cloud: a **PySpark ETL pipeline** on Dataproc cleans 500,000 Chicago crime
records into BigQuery every night, and a **Streamlit intelligence app** analyses that table with statistics,
machine learning and Generative AI (Gemini embeddings, RAG and natural-language SQL).

---

## 🏗️ Architecture

```
BigQuery Public Data (chicago_crime.crime)
        ↓  extract()                     ┐
PySpark on GCP Dataproc                  │  Part 1: chicago_pipeline.py
        ↓  transform()                   │  Cloud Scheduler, midnight
BigQuery  de_practice.chicago_crime_clean┘
        ↓
        ├── Part 2: RAG layer ─ Gemini embeddings → cosine-similarity search → Gemini answer
        │
        └── Part 3: Intelligence app (Streamlit)
              Data quality · Statistics · Forecast · Arrest model · Risk index · Ask in SQL · Ask the records
```

---

## 📊 Dataset

- **Source:** BigQuery Public Data, `bigquery-public-data.chicago_crime.crime`
- **Extracted:** 500,000 rows (2020 onwards); **493,455 rows** after cleaning
- **Total public dataset:** 8.5 million rows (2001–2026)

---

## 🔧 Part 1: ETL pipeline (`chicago_pipeline.py`)

| Transform | Description |
|-----------|-------------|
| Null handling | Dropped 6,545 rows with missing GPS coordinates |
| fillna | Filled missing location descriptions with UNKNOWN |
| month, hour | Extracted from the datetime column |
| is_night | True if the crime occurred between 8 PM and 4:59 AM |
| is_arrested | Arrest flag as an integer |
| district, ward, community_area | Location columns for the risk index and model (missing → -1) |

---

## 🤖 Part 2: RAG layer

Ask questions about specific incidents in plain English. The app finds the most similar records and Gemini
answers using only those records, citing their IDs.

| Step | Description |
|------|-------------|
| Sampling | 894 records sampled evenly across every year and crime type (stratified; sized to the Gemini free-tier quota) |
| Record text | One sentence per record with type, description, place, date, weekday, time of day, arrest and domestic flags |
| Embedding | `gemini-embedding-001`, 3,072 dimensions, `RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY` task types |
| Vector storage | Local NumPy index (current setup). The code can also store them in BigQuery (`ARRAY<FLOAT64>`) with `RAG_BACKEND=bigquery` |
| Retrieval | Cosine similarity on normalised vectors, top 8 records. With `RAG_BACKEND=bigquery` it uses BigQuery `VECTOR_SEARCH` instead (written, not yet run) |
| Answer | Gemini answers only from the retrieved records and cites record IDs |

Counting questions ("how many thefts in 2024?") are sent to the SQL tab instead, because a sample can't count.

The first version (`Rag_pipeline.ipynb`) embedded the first 500 rows with no ordering, which were mostly from 2020, and computed
similarity in Pandas. The notebook is kept as the exploration history.

---

## 📈 Part 3: Intelligence app (`app.py`)

| Tab | What it does | Tools |
|---|---|---|
| Data quality | Re-validates the pipeline output: missing values, duplicates, coordinates, small groups | Pandas |
| Statistics | Arrest rates with 95% confidence intervals, chi-square, two-proportion z-test, Kruskal-Wallis, logistic regression (odds ratios) | SciPy, Statsmodels |
| Forecast | Monthly crime forecast with 95% intervals, backtested against "same month last year", residual check | Statsmodels SARIMA |
| Arrest model | Arrest likelihood from what is known at report time; Optuna tuning, 5-run stability check, permutation importance, calibration, what-if tool | scikit-learn, Optuna |
| Anomalies & risk index | Weekly spikes per community area and a composite 0–100 risk index with a weight-sensitivity check | scikit-learn (Isolation Forest) |
| Ask the data (SQL) | Question → SQL → safety check → read-only DuckDB copy of the table, with a rule-based fallback | Gemini, sqlglot, DuckDB |
| Ask the records (RAG) | Part 2, in the app | Gemini embeddings, NumPy cosine similarity |

Every results tab has an **"Explain in plain English"** button. Gemini summarises the computed results only, and the
app rejects any summary containing a number that isn't in the results, falling back to a fixed template.

---

## 📈 Key insights (pipeline output, December 2026 run)

| Crime type | Total cases | Arrest rate |
|---|---|---|
| 🥇 THEFT | 96,233 | 6.11% |
| BATTERY | 94,933 | 16.02% |
| CRIMINAL DAMAGE | 59,459 | 3.77% |
| ASSAULT | 48,607 | 10.72% |
| MOTOR VEHICLE THEFT | 41,598 | 3.00% |

- **THEFT** is the most common crime, with only a **6.11% arrest rate**
- **BATTERY** has the highest arrest rate **among the five most common crime types** (16.02%)
- **25.06%** arrest rate across all 8.5 million crimes in the full public dataset

---

## 🚀 How to run

### Part 1: deploy the ETL pipeline to Dataproc
```bash
gsutil cp chicago_pipeline.py gs://your-bucket/scripts/
gcloud dataproc jobs submit pyspark gs://your-bucket/scripts/chicago_pipeline.py \
    --cluster=your-cluster --region=asia-south1
```

Automate it with Cloud Scheduler:
```bash
gcloud scheduler jobs create http chicago-pipeline-schedule \
    --schedule="0 0 * * *" \
    --uri="https://dataproc.googleapis.com/v1/projects/YOUR_PROJECT/regions/asia-south1/jobs" \
    --message-body='{"placement":{"clusterName":"your-cluster"},"pysparkJob":{"mainPythonFileUri":"gs://your-bucket/scripts/chicago_pipeline.py"}}' \
    --time-zone="Asia/Kolkata"
```

### Parts 2 and 3: intelligence app (runs locally)
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                     # paste your GEMINI_API_KEY
gcloud auth application-default login                    # lets Python read your BigQuery tables

python scripts/fetch_data.py                             # reads de_practice.chicago_crime_clean
python scripts/prepare_data.py                           # validate, add features, build read-only DuckDB
python scripts/train_model.py --trials 30                # train + tune the arrest model (~5-15 min)
python scripts/build_rag_index.py --n 900 --backend local  # embed records (~10 min on the free tier)
python scripts/make_report.py                            # optional: Matplotlib/Seaborn figures + Excel tables

streamlit run app.py
pytest -q                                                # SQL safety, validation, fallbacks, RAG
```

If Gemini says "model not found", run `python scripts/list_models.py` and set `GEMINI_MODEL` in `.env`.
Without an API key the app still runs: SQL questions and explanations use their rule-based fallbacks; only RAG needs the key.

---

## 🧪 Methods, assumptions and limitations

**Data.** The app reads the pipeline's cleaned table and re-runs the cleaning checks as verification. On pipeline output,
every cleaning step should remove 0 rows. These are *reported* crimes, so changes in reporting or policing show up as changes in the data.

**Statistical tests.** Arrest-rate intervals use the Wilson method. Chi-square is reported with Cramér's V, because with
~500K rows tiny effects become "significant". Daily counts are skewed, so day-of-week differences use Kruskal-Wallis
(Shapiro-Wilk result shown). The logistic regression shows associations, not causes.

**Forecast.** SARIMA(1,1,1)(0,1,1,12) on monthly counts, last month dropped if incomplete. Validated on the last 6
months against "same month last year"; the app says so if the model does not win. Ljung-Box checks the residuals.

**Arrest model.**
- *Target:* whether a crime is recorded with an arrest.
- *Features:* crime type, location type, district, hour, month, weekday, weekend, night, domestic.
- *Leakage:* `description` is excluded, because some descriptions are only recorded after an arrest.
- *Split:* time-based. The model is tested on the most recent 20% of records.
- *Comparison and tuning:* a logistic regression baseline vs gradient boosting tuned with Optuna (metric PR-AUC, because arrests are the minority class). The best settings are retrained 5 times to check stability, and calibration is shown by decile.
- *Limitation:* recorded arrests reflect policing decisions too, so the model must not be used to judge people or neighbourhoods.

**Risk index.** For each community area over the last 12 weeks, five indicators are scaled 0–1 and weighted:
volume 30%, violent share 25%, trend 20%, low arrest rate 15%, night share 10%. Areas with fewer than 30 crimes are not
scored. The weights are a judgement call, so the app re-ranks under 100 random weightings and reports how often each area stays in the top 10.

**Anomalies.** A robust z-score (median/MAD) flags area-weeks with |z| ≥ 3.5, with Isolation Forest as a second check.

**SQL safety.**
1. `sqlglot` allows only a single SELECT on the `crimes` table: no DDL/DML, PRAGMA, ATTACH, COPY or file functions.
2. A `LIMIT 500` is always enforced.
3. DuckDB opens with `read_only=True` and external access disabled.
4. If the AI route fails, a rule-based mapper answers common questions.

---

## 📁 Project structure
```
chicago-crime-de-pipeline/
├── chicago_pipeline.py      ← Part 1: PySpark ETL (Dataproc)
├── Rag_pipeline.ipynb       ← first RAG prototype (exploration history)
├── app.py                   ← Parts 2 + 3: Streamlit intelligence app
├── src/
│   ├── data.py              ← load pipeline table, validate, features
│   ├── stats_analysis.py    ← SciPy / Statsmodels tests + logistic regression
│   ├── forecasting.py       ← SARIMA forecast + backtest
│   ├── model.py             ← scikit-learn + Optuna arrest model
│   ├── anomaly.py           ← robust z-score, Isolation Forest, risk index
│   ├── sql_guard.py         ← question → safe read-only SQL with fallback
│   ├── rag.py               ← embeddings, cosine retrieval (local or BigQuery), grounded answers
│   ├── explain.py           ← controlled AI explanations with number check
│   ├── llm.py               ← Gemini client (throttling + retries)
│   └── config.py            ← project, tables, models (override in .env)
├── scripts/                 ← fetch, prepare, train, build RAG index, report
├── tests/                   ← pytest suite + fake-data generator (tests only)
├── requirements.txt
└── README.md
```

---

## 👤 Author

**Priyanshu Pandita**
- GitHub: [@Priyanshupandita07](https://github.com/Priyanshupandita07)
- LinkedIn: [priyanshu-pandita](https://linkedin.com/in/priyanshu-pandita)
