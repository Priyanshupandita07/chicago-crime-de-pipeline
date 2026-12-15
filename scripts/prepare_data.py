"""Clean + engineer features, write the clean parquet, the quality report, and a read-only DuckDB file.

  python scripts/prepare_data.py            # uses data/crimes_raw.parquet
  python scripts/prepare_data.py --raw my.csv
"""
import argparse
import sys
from pathlib import Path

import duckdb

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import config, data  # noqa: E402

SQL_COLUMNS = ["id", "date", "year", "month", "hour", "day_of_week", "is_weekend", "is_night",
               "primary_type", "description", "location_description", "arrest", "domestic",
               "district", "community_area", "latitude", "longitude"]


def build_duckdb(df, path=config.DUCKDB_PATH):
    path.unlink(missing_ok=True)
    con = duckdb.connect(str(path))
    con.register("src", df[SQL_COLUMNS].rename(columns={"id": "unique_key"}))  # same name as BigQuery
    con.execute("CREATE TABLE crimes AS SELECT * FROM src")
    con.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--raw", default=str(config.RAW_PATH))
    a = p.parse_args()

    df, report = data.prepare(a.raw)
    config.DATA_DIR.mkdir(exist_ok=True)
    df.to_parquet(config.CLEAN_PATH, index=False)
    data.save_quality_report(report)
    build_duckdb(df)

    print(f"Raw rows: {report['rows']:,}  ->  clean rows: {report['rows_after_cleaning']:,}")
    for step in report["cleaning_log"]:
        print(f"  {step['step']}: {step['rows_affected']:,}")
    for c in report["checks"]:
        print(f"  [{'PASS' if c['passed'] else 'WARN'}] {c['check']} ({c['detail']})")


if __name__ == "__main__":
    main()
