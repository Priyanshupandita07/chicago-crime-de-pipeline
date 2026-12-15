"""Load, profile, validate and engineer features for the Chicago crimes data.

Primary input is the output of chicago_pipeline.py (BigQuery table de_practice.chicago_crime_clean):
unique_key, date, primary_type, description, location_description, arrest, domestic, year,
latitude, longitude, month, hour, is_night, is_arrested (+ district, ward, community_area once the
updated pipeline has run). Raw public-dataset exports with the same column names also work.

Because the pipeline already cleans the data, clean() here acts as a verification step:
on pipeline output every step should touch 0 rows, which the Data quality tab shows.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

REQUIRED_COLUMNS = [
    "id", "date", "primary_type", "description", "location_description",
    "arrest", "domestic", "latitude", "longitude",
]
SPATIAL_COLUMNS = ["district", "community_area"]   # added to the pipeline extract in Dec 2026

VIOLENT_TYPES = {
    "HOMICIDE", "CRIMINAL SEXUAL ASSAULT", "ROBBERY", "ASSAULT", "BATTERY",
    "KIDNAPPING", "HUMAN TRAFFICKING", "WEAPONS VIOLATION",
}


def load_raw(path: Path | str = config.RAW_PATH) -> pd.DataFrame:
    path = Path(path)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    if "id" not in df.columns and "unique_key" in df.columns:
        df = df.rename(columns={"unique_key": "id"})
    df["id"] = df["id"].astype(str)
    for c in SPATIAL_COLUMNS:
        if c not in df.columns:
            df[c] = pd.NA
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing columns: {missing}")
    return df


def _to_bool(s: pd.Series) -> pd.Series:
    if s.dtype == bool:
        return s
    return s.astype(str).str.strip().str.lower().isin(["true", "1", "t", "yes", "y"])


def quality_report(df: pd.DataFrame) -> dict:
    """Profile raw data before cleaning: missing values, duplicates, ranges, sample sizes."""
    n = len(df)
    missing = df[REQUIRED_COLUMNS + SPATIAL_COLUMNS].isna().sum()
    dates = pd.to_datetime(df["date"], errors="coerce")
    dup_ids = int(df["id"].duplicated().sum())
    lat = pd.to_numeric(df["latitude"], errors="coerce")
    lon = pd.to_numeric(df["longitude"], errors="coerce")
    out_of_bounds = int((lat.notna() & ~lat.between(41.6, 42.1)).sum()
                        + (lon.notna() & ~lon.between(-87.95, -87.5)).sum())
    type_counts = df["primary_type"].value_counts()
    small_types = type_counts[type_counts < config.MIN_GROUP_SIZE]

    checks = [
        {"check": "At least 10,000 rows for modelling", "passed": n >= 10_000, "detail": f"{n:,} rows"},
        {"check": "No duplicate record IDs", "passed": dup_ids == 0, "detail": f"{dup_ids:,} duplicates"},
        {"check": "Dates parse correctly", "passed": int(dates.isna().sum()) == 0,
         "detail": f"{int(dates.isna().sum()):,} unparseable"},
        {"check": "Coordinates missing for under 5% of rows",
         "passed": missing["latitude"] / max(n, 1) < 0.05,
         "detail": f"{missing['latitude'] / max(n, 1):.2%} missing"},
        {"check": "Coordinates inside Chicago bounds", "passed": out_of_bounds == 0,
         "detail": f"{out_of_bounds:,} out of bounds"},
        {"check": "District and community area available (needed for risk index)",
         "passed": bool(df["community_area"].notna().any()),
         "detail": "present" if df["community_area"].notna().any()
         else "missing - re-run the updated chicago_pipeline.py"},
        {"check": f"Crime types with fewer than {config.MIN_GROUP_SIZE} rows", "passed": len(small_types) == 0,
         "detail": f"{len(small_types)} small types (grouped as OTHER for modelling)"},
    ]
    return {
        "rows": n,
        "date_min": str(dates.min()), "date_max": str(dates.max()),
        "missing_by_column": {k: int(v) for k, v in missing.items()},
        "missing_pct_by_column": {k: round(float(v) / max(n, 1) * 100, 2) for k, v in missing.items()},
        "duplicate_ids": dup_ids,
        "out_of_bounds_coordinates": out_of_bounds,
        "checks": checks,
    }


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, list[dict]]:
    """Return cleaned data plus a log of every step and how many rows it touched."""
    log: list[dict] = []
    df = df.copy()
    n0 = len(df)

    df = df.drop_duplicates(subset="id")
    log.append({"step": "Drop duplicate IDs", "rows_affected": n0 - len(df)})

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    if getattr(df["date"].dt, "tz", None) is not None:
        # BigQuery labels these timestamps UTC but they are Chicago local times; drop the label
        # without converting, so hour/is_night match chicago_pipeline.py exactly.
        df["date"] = df["date"].dt.tz_localize(None)
    n = len(df)
    df = df.dropna(subset=["date", "primary_type"])
    log.append({"step": "Drop rows with no date or crime type", "rows_affected": n - len(df)})

    for c in ["latitude", "longitude", "district", "community_area"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    n = len(df)
    df = df.dropna(subset=["latitude", "longitude"])
    log.append({"step": "Drop rows with null GPS coordinates", "rows_affected": n - len(df)})

    n_fill = int(df["location_description"].isna().sum())
    df["location_description"] = df["location_description"].fillna("UNKNOWN").str.upper().str.strip()
    log.append({"step": "Fill missing location descriptions with UNKNOWN", "rows_affected": n_fill})

    df["arrest"] = _to_bool(df["arrest"])
    df["domestic"] = _to_bool(df["domestic"])
    df["primary_type"] = df["primary_type"].str.upper().str.strip()
    df["district"] = df["district"].fillna(-1).astype(int)
    df["community_area"] = df["community_area"].fillna(-1).astype(int)
    return df.reset_index(drop=True), log


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    d = df["date"]
    df["year"] = d.dt.year
    df["month"] = d.dt.month
    df["hour"] = d.dt.hour
    df["day_of_week"] = d.dt.dayofweek          # 0 = Monday
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    # Same definition as chicago_pipeline.py: 20:00 to 04:59
    df["is_night"] = ((df["hour"] >= 20) | (df["hour"] <= 4)).astype(int)
    df["is_arrested"] = df["arrest"].astype(int)
    df["is_domestic"] = df["domestic"].astype(int)
    df["is_violent"] = df["primary_type"].isin(VIOLENT_TYPES).astype(int)
    df["week"] = d.dt.to_period("W-SUN").dt.start_time
    return df


def prepare(raw_path: Path | str = config.RAW_PATH) -> tuple[pd.DataFrame, dict]:
    raw = load_raw(raw_path)
    report = quality_report(raw)
    cleaned, log = clean(raw)
    report["cleaning_log"] = log
    report["rows_after_cleaning"] = len(cleaned)
    return add_features(cleaned), report


def save_quality_report(report: dict, path: Path = config.QUALITY_PATH) -> None:
    path.write_text(json.dumps(report, indent=2, default=str))


def load_clean(path: Path | str = config.CLEAN_PATH) -> pd.DataFrame:
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    df["week"] = pd.to_datetime(df["week"])
    return df


def group_small_categories(s: pd.Series, top_n: int, other: str = "OTHER") -> pd.Series:
    keep = s.value_counts().nlargest(top_n).index
    return s.where(s.isin(keep), other)


def stratified_sample(df: pd.DataFrame, n: int, by: str, seed: int = config.RANDOM_STATE) -> pd.DataFrame:
    if len(df) <= n:
        return df
    frac = n / len(df)
    # groupby().sample keeps every column on both pandas 2 and 3
    return df.groupby(by, group_keys=False).sample(frac=frac, random_state=seed).reset_index(drop=True)


def has_spatial(df: pd.DataFrame) -> bool:
    """True when district/community_area came through from the pipeline."""
    return bool((df["community_area"] > 0).any())
