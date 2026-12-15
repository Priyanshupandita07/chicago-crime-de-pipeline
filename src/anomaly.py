"""Anomaly detection and a composite community-area risk index."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

from . import config

# Weights for the composite risk index (documented in the README; must sum to 1)
RISK_WEIGHTS = {
    "volume": 0.30,          # recent weekly crime volume
    "trend": 0.20,           # % change, last 12 weeks vs the 12 before
    "violent_share": 0.25,   # share of violent crimes
    "night_share": 0.10,     # share of crimes at night
    "low_arrest": 0.15,      # 1 - arrest rate (lower clearance = higher risk)
}


def weekly_counts(df: pd.DataFrame) -> pd.DataFrame:
    """Complete area x week grid of counts (missing weeks = 0). Last partial week dropped."""
    last_full_week = df["week"].max() - pd.Timedelta(weeks=1)
    d = df[(df["week"] <= last_full_week) & (df["community_area"] > 0)]
    wc = d.groupby(["community_area", "week"]).size().rename("n")
    idx = pd.MultiIndex.from_product([wc.index.levels[0], sorted(d["week"].unique())],
                                     names=["community_area", "week"])
    return wc.reindex(idx, fill_value=0).reset_index()


def robust_z_anomalies(wc: pd.DataFrame, recent_weeks: int = 4, threshold: float = 3.5) -> pd.DataFrame:
    """Flag area-weeks in the recent window whose count is far from that area's history.

    Uses median and MAD (robust to past spikes) instead of mean and std.
    """
    weeks = sorted(wc["week"].unique())
    cutoff = weeks[-recent_weeks]
    hist = wc[wc["week"] < cutoff].groupby("community_area")["n"]
    base = pd.DataFrame({"median": hist.median(),
                         "mad": hist.apply(lambda x: np.median(np.abs(x - np.median(x))))})
    recent = wc[wc["week"] >= cutoff].merge(base, left_on="community_area", right_index=True)
    recent["robust_z"] = 0.6745 * (recent["n"] - recent["median"]) / recent["mad"].replace(0, np.nan)
    recent["is_anomaly"] = recent["robust_z"].abs() >= threshold
    return recent.sort_values("robust_z", ascending=False).reset_index(drop=True)


def isolation_forest_anomalies(wc: pd.DataFrame, contamination: float = 0.01) -> pd.DataFrame:
    """Multivariate check: count, change vs previous week, and deviation from the area's 12-week average."""
    d = wc.sort_values(["community_area", "week"]).copy()
    g = d.groupby("community_area")["n"]
    d["wow_change"] = g.diff().fillna(0)
    d["vs_12w_avg"] = d["n"] - g.transform(lambda x: x.shift(1).rolling(12, min_periods=4).mean())
    d = d.dropna()
    X = d[["n", "wow_change", "vs_12w_avg"]]
    iso = IsolationForest(contamination=contamination, random_state=config.RANDOM_STATE, n_estimators=300)
    d["if_flag"] = iso.fit_predict(X) == -1
    d["if_score"] = -iso.score_samples(X)
    return d.sort_values("if_score", ascending=False).reset_index(drop=True)


def _minmax(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng else s * 0


def risk_index(df: pd.DataFrame, weeks: int = 12, min_n: int = config.MIN_GROUP_SIZE,
               weights: dict | None = None) -> pd.DataFrame:
    """Composite 0-100 index per community area from five min-max scaled indicators."""
    weights = weights or RISK_WEIGHTS
    end = df["date"].max()
    recent = df[df["date"] > end - pd.Timedelta(weeks=weeks)]
    prior = df[(df["date"] <= end - pd.Timedelta(weeks=weeks)) & (df["date"] > end - pd.Timedelta(weeks=2 * weeks))]
    r = recent[recent["community_area"] > 0].groupby("community_area")
    ind = pd.DataFrame({
        "n_recent": r.size(),
        "volume": r.size() / weeks,
        "violent_share": r["is_violent"].mean(),
        "night_share": r["is_night"].mean(),
        "arrest_rate": r["is_arrested"].mean(),
    })
    n_prior = prior[prior["community_area"] > 0].groupby("community_area").size()
    ind["trend"] = (ind["n_recent"] / n_prior.reindex(ind.index).replace(0, np.nan) - 1).fillna(0)
    ind["low_arrest"] = 1 - ind["arrest_rate"]
    ind["enough_data"] = ind["n_recent"] >= min_n

    # Only areas with enough recent crimes are scored; tiny areas would rank high on noise alone.
    ok = ind[ind["enough_data"]]
    score = sum(_minmax(ok[k]) * w for k, w in weights.items())
    ind["risk_index"] = (score * 100).round(1)          # NaN for areas with too little data
    ind["rank"] = ind["risk_index"].rank(ascending=False, method="min").astype("Int64")
    return ind.sort_values("risk_index", ascending=False, na_position="last").reset_index()


def index_weight_sensitivity(df: pd.DataFrame, n_draws: int = 200, top_k: int = 10) -> pd.DataFrame:
    """How stable is the top-k when weights are randomly perturbed (Dirichlet around the defaults)?"""
    rng = np.random.default_rng(config.RANDOM_STATE)
    alpha = np.array(list(RISK_WEIGHTS.values())) * 50
    counts: dict[int, int] = {}
    for _ in range(n_draws):
        w = dict(zip(RISK_WEIGHTS, rng.dirichlet(alpha)))
        for a in risk_index(df, weights=w).head(top_k)["community_area"]:
            counts[a] = counts.get(a, 0) + 1
    out = pd.Series(counts, name="times_in_top").sort_values(ascending=False).to_frame()
    out["share_of_draws"] = (out["times_in_top"] / n_draws).round(3)
    return out.reset_index(names="community_area")
