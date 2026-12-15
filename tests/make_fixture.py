"""Generate a FAKE dataset with the real schema, only for testing the code.

Never report numbers from this file - run scripts/fetch_data.py for the real data.
  python tests/make_fixture.py --rows 60000 --out data/crimes_raw.parquet
"""
import argparse

import numpy as np
import pandas as pd

TYPES = {  # name: (share, base arrest probability)
    "THEFT": (0.22, 0.06), "BATTERY": (0.18, 0.16), "CRIMINAL DAMAGE": (0.11, 0.04),
    "ASSAULT": (0.09, 0.10), "DECEPTIVE PRACTICE": (0.07, 0.03), "MOTOR VEHICLE THEFT": (0.08, 0.02),
    "OTHER OFFENSE": (0.06, 0.12), "ROBBERY": (0.04, 0.07), "BURGLARY": (0.04, 0.05),
    "NARCOTICS": (0.03, 0.95), "WEAPONS VIOLATION": (0.03, 0.55), "CRIMINAL TRESPASS": (0.02, 0.45),
    "HOMICIDE": (0.004, 0.40), "PUBLIC PEACE VIOLATION": (0.016, 0.50),
    "GAMBLING": (0.0005, 0.9),
}
LOCS = ["STREET", "RESIDENCE", "APARTMENT", "SIDEWALK", "PARKING LOT", "SMALL RETAIL STORE",
        "RESTAURANT", "ALLEY", "DEPARTMENT STORE", "GAS STATION", "CTA TRAIN", "SCHOOL"]


def make(rows: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    names = list(TYPES)
    share = np.array([TYPES[t][0] for t in names]); share /= share.sum()
    ptype = rng.choice(names, rows, p=share)
    days = (pd.Timestamp("2026-11-30") - pd.Timestamp("2020-01-01")).days
    day = rng.integers(0, days, rows)
    season = 1 + 0.25 * np.sin(2 * np.pi * (day % 365) / 365 - 1.2)
    keep = rng.random(rows) < season / season.max()
    hour_p = np.array([3, 2, 2, 1, 1, 1, 2, 3, 4, 5, 5, 6, 7, 6, 6, 6, 6, 6, 6, 6, 5, 5, 4, 4], float)
    hour = rng.choice(24, rows, p=hour_p / hour_p.sum())
    date = pd.Timestamp("2020-01-01") + pd.to_timedelta(day, "D") + pd.to_timedelta(hour, "h") \
        + pd.to_timedelta(rng.integers(0, 60, rows), "m")
    area = rng.integers(1, 78, rows)
    district = (area % 22) + 1
    domestic = rng.random(rows) < np.where(np.isin(ptype, ["BATTERY", "ASSAULT"]), 0.35, 0.05)
    loc = rng.choice(LOCS, rows)
    base = np.array([TYPES[t][1] for t in ptype])
    logit = np.log(base / (1 - base)) + 0.25 * domestic + 0.15 * ((hour >= 20) | (hour < 6)) \
        + 0.3 * (area < 20) - 0.2 * (loc == "RESIDENCE")
    arrest = rng.random(rows) < 1 / (1 + np.exp(-logit))
    lat = 41.65 + rng.random(rows) * 0.4
    lon = -87.9 + rng.random(rows) * 0.35
    df = pd.DataFrame({
        "id": np.arange(10_000_000, 10_000_000 + rows).astype(str),
        "case_number": [f"JK{n:06d}" for n in range(rows)], "date": date, "block": "0000X N FAKE ST",
        "iucr": "0000", "primary_type": ptype, "description": "FAKE DESCRIPTION",
        "location_description": loc, "arrest": arrest, "domestic": domestic, "beat": "0000",
        "district": district.astype(str), "ward": "1", "community_area": area.astype(str),
        "fbi_code": "00", "year": date.year, "latitude": lat, "longitude": lon,
    })[keep]
    # inject realistic data-quality problems
    idx = df.sample(frac=0.013, random_state=seed).index
    df.loc[idx, ["latitude", "longitude"]] = np.nan
    df.loc[df.sample(frac=0.004, random_state=seed + 1).index, "location_description"] = None
    df = pd.concat([df, df.sample(25, random_state=seed + 2)])
    # anomaly: spike in area 25 during last 4 weeks
    spike = df[(df["community_area"] == "25")].sample(600, replace=True, random_state=seed + 3).copy()
    spike["date"] = pd.Timestamp("2026-11-05") + pd.to_timedelta(rng.integers(0, 24 * 25, len(spike)), "h")
    spike["id"] = [str(20_000_000 + i) for i in range(len(spike))]
    return pd.concat([df, spike]).reset_index(drop=True)


def as_pipeline_output(raw: pd.DataFrame, spatial: bool = True) -> pd.DataFrame:
    """Shape fake raw rows like de_practice.chicago_crime_clean (what chicago_pipeline.py writes)."""
    d = raw.dropna(subset=["latitude", "longitude"]).copy()
    d["location_description"] = d["location_description"].fillna("UNKNOWN")
    d = d.rename(columns={"id": "unique_key"})
    d["date"] = pd.to_datetime(d["date"]).dt.tz_localize("UTC")      # BigQuery returns UTC-labelled
    d["month"], d["hour"] = d["date"].dt.month, d["date"].dt.hour
    d["is_night"] = (d["hour"] >= 20) | (d["hour"] <= 4)
    d["is_arrested"] = d["arrest"].astype(int)
    cols = ["unique_key", "date", "primary_type", "description", "location_description", "arrest",
            "domestic", "year", "latitude", "longitude", "month", "hour", "is_night", "is_arrested"]
    if spatial:
        for c in ["district", "ward", "community_area"]:
            d[c] = d[c].astype(int)
        cols += ["district", "ward", "community_area"]
    return d[cols]


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=int, default=60_000)
    p.add_argument("--out", default="data/crimes_raw.parquet")
    p.add_argument("--schema", choices=["raw", "pipeline", "pipeline-old"], default="pipeline",
                   help="pipeline = updated pipeline output; pipeline-old = before district/community_area")
    a = p.parse_args()
    d = make(a.rows)
    if a.schema != "raw":
        d = as_pipeline_output(d.drop_duplicates("id"), spatial=(a.schema == "pipeline"))
    d.to_parquet(a.out, index=False)
    print(f"wrote {len(d):,} FAKE rows to {a.out}")
