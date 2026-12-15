"""Get Chicago crime records into data/crimes_raw.parquet for the intelligence app.

Sources:
  --source pipeline  (default) YOUR cleaned table from chicago_pipeline.py
                     (de_practice.chicago_crime_clean), so the app analyses exactly the rows
                     your pipeline produced. Needs: gcloud auth application-default login
  --source bigquery  raw bigquery-public-data.chicago_crime.crime
  --source socrata   raw City of Chicago open-data API, no GCP account needed

Examples:
  python scripts/fetch_data.py
  python scripts/fetch_data.py --source socrata --rows 500000
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config  # noqa: E402

COLUMNS = ["id", "case_number", "date", "block", "iucr", "primary_type", "description",
           "location_description", "arrest", "domestic", "beat", "district", "ward",
           "community_area", "fbi_code", "year", "latitude", "longitude"]
SOCRATA_URL = "https://data.cityofchicago.org/resource/ijzp-q8t2.json"


def fetch_socrata(start: str, rows: int, page: int = 50_000) -> pd.DataFrame:
    import requests

    frames, offset = [], 0
    while offset < rows:
        limit = min(page, rows - offset)
        params = {
            "$select": ",".join(COLUMNS),
            "$where": f"date >= '{start}T00:00:00'",
            "$order": "date DESC, id",
            "$limit": limit,
            "$offset": offset,
        }
        for attempt in range(4):
            try:
                r = requests.get(SOCRATA_URL, params=params, timeout=120)
                r.raise_for_status()
                break
            except Exception as e:  # network hiccup: back off and retry
                if attempt == 3:
                    raise
                print(f"  retry {attempt + 1} after error: {e}")
                time.sleep(2 ** attempt)
        batch = pd.DataFrame(r.json())
        if batch.empty:
            break
        frames.append(batch)
        offset += len(batch)
        print(f"  fetched {offset:,} rows")
        if len(batch) < limit:
            break
    return pd.concat(frames, ignore_index=True)


def fetch_bigquery(start: str, rows: int, project: str | None) -> pd.DataFrame:
    from google.cloud import bigquery

    client = bigquery.Client(project=project)
    sql = f"""
        SELECT {", ".join(COLUMNS)}
        FROM `bigquery-public-data.chicago_crime.crime`
        WHERE date >= TIMESTAMP('{start}')
        ORDER BY date DESC
        LIMIT {int(rows)}
    """
    return client.query(sql).to_dataframe()


def fetch_pipeline_table() -> pd.DataFrame:
    from google.cloud import bigquery

    client = bigquery.Client(project=config.GCP_PROJECT)
    table = f"{config.GCP_PROJECT}.{config.BQ_CLEAN_TABLE}"
    print(f"Reading {table} ...")
    return client.query(f"SELECT * FROM `{table}`", location=config.BQ_LOCATION).to_dataframe()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", choices=["pipeline", "socrata", "bigquery"], default="pipeline")
    p.add_argument("--start", default="2020-01-01")
    p.add_argument("--rows", type=int, default=500_000)
    p.add_argument("--project", default=config.GCP_PROJECT, help="GCP project for BigQuery billing")
    a = p.parse_args()

    if a.source == "pipeline":
        df = fetch_pipeline_table()
    else:
        print(f"Fetching up to {a.rows:,} rows since {a.start} from {a.source} ...")
        df = fetch_socrata(a.start, a.rows) if a.source == "socrata" else fetch_bigquery(a.start, a.rows, a.project)
    config.DATA_DIR.mkdir(exist_ok=True)
    df = df.astype({c: "string" for c in ["id", "unique_key", "case_number", "beat", "district", "ward", "community_area"]
                    if c in df.columns})
    df.to_parquet(config.RAW_PATH, index=False)
    print(f"Saved {len(df):,} rows to {config.RAW_PATH}")


if __name__ == "__main__":
    main()
