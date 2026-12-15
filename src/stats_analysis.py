"""Statistical testing with SciPy and Statsmodels.

Every function returns plain dicts / DataFrames so results can be shown in Streamlit
and passed (as JSON) to the LLM for a plain-English explanation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy import stats
from statsmodels.stats.proportion import proportion_confint, proportions_ztest

from . import config
from .data import group_small_categories


def arrest_rate_by(df: pd.DataFrame, col: str, min_n: int = config.MIN_GROUP_SIZE) -> pd.DataFrame:
    """Arrest rate per group with 95% Wilson confidence intervals and a small-sample flag."""
    g = df.groupby(col)["is_arrested"].agg(arrests="sum", n="count").reset_index()
    lo, hi = proportion_confint(g["arrests"], g["n"], alpha=0.05, method="wilson")
    g["arrest_rate"] = g["arrests"] / g["n"]
    g["ci_low"], g["ci_high"] = lo, hi
    g["enough_data"] = g["n"] >= min_n
    return g.sort_values("n", ascending=False).reset_index(drop=True)


def cramers_v(table: np.ndarray) -> float:
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.sum()
    r, k = table.shape
    return float(np.sqrt(chi2 / (n * (min(r, k) - 1))))


def chi_square_night_vs_arrest(df: pd.DataFrame) -> dict:
    """Is arrest outcome independent of the crime happening at night?"""
    table = pd.crosstab(df["is_night"], df["is_arrested"]).values
    chi2, p, dof, expected = stats.chi2_contingency(table)
    return {
        "test": "Chi-square test of independence: night-time vs arrest",
        "chi2": round(float(chi2), 3), "dof": int(dof), "p_value": float(p),
        "cramers_v": round(cramers_v(table), 4),
        "assumption_ok": bool((expected >= 5).all()),
        "assumption": "All expected cell counts >= 5",
        "significant_at_5pct": bool(p < 0.05),
    }


def ztest_weekend_vs_weekday(df: pd.DataFrame) -> dict:
    """Two-proportion z-test: is the weekend arrest rate different from the weekday rate?"""
    g = df.groupby("is_weekend")["is_arrested"].agg(["sum", "count"])
    z, p = proportions_ztest(g["sum"].values, g["count"].values)
    rates = (g["sum"] / g["count"]).to_dict()
    return {
        "test": "Two-proportion z-test: weekend vs weekday arrest rate",
        "weekday_rate": round(float(rates.get(0, np.nan)), 4),
        "weekend_rate": round(float(rates.get(1, np.nan)), 4),
        "z": round(float(z), 3), "p_value": float(p),
        "n_weekday": int(g["count"].get(0, 0)), "n_weekend": int(g["count"].get(1, 0)),
        "significant_at_5pct": bool(p < 0.05),
    }


def kruskal_daily_counts_by_weekday(df: pd.DataFrame) -> dict:
    """Do daily crime counts differ by day of week? (non-parametric, counts are skewed)"""
    daily = df.groupby(df["date"].dt.date).agg(n=("id", "count"), dow=("day_of_week", "first"))
    groups = [g["n"].values for _, g in daily.groupby("dow")]
    h, p = stats.kruskal(*groups)
    shapiro_p = float(stats.shapiro(daily["n"].sample(min(len(daily), 4000), random_state=0))[1])
    return {
        "test": "Kruskal-Wallis: daily crime counts across days of week",
        "h": round(float(h), 3), "p_value": float(p),
        "normality_p_value": shapiro_p,
        "why_nonparametric": "Shapiro-Wilk rejects normality of daily counts" if shapiro_p < 0.05
        else "Counts look roughly normal; Kruskal-Wallis is still valid",
        "median_by_weekday": {int(k): float(v) for k, v in daily.groupby("dow")["n"].median().items()},
        "significant_at_5pct": bool(p < 0.05),
    }


def logistic_regression(df: pd.DataFrame, max_rows: int = 150_000) -> dict:
    """Statsmodels logit: which factors change the odds of an arrest, holding others fixed?"""
    d = df.sample(min(len(df), max_rows), random_state=config.RANDOM_STATE).copy()
    d["crime_type"] = group_small_categories(d["primary_type"], 10)
    ref = d["crime_type"].value_counts().index[0]
    formula = (f"is_arrested ~ is_night + is_weekend + is_domestic "
               f"+ C(crime_type, Treatment(reference='{ref}'))")
    res = smf.logit(formula, data=d).fit(disp=False, maxiter=200)
    ci = res.conf_int()
    out = pd.DataFrame({
        "odds_ratio": np.exp(res.params),
        "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]),
        "p_value": res.pvalues,
    }).drop(index="Intercept")
    out.index = (out.index.str.replace(r"C\(crime_type, Treatment\(reference='.*'\)\)\[T\.", "type: ", regex=True)
                 .str.replace("]", "", regex=False))
    return {
        "reference_crime_type": ref,
        "n": int(res.nobs),
        "pseudo_r2": round(float(res.prsquared), 4),
        "llr_p_value": float(res.llr_pvalue),
        "converged": bool(res.mle_retvals.get("converged", True)),
        "table": out.reset_index(names="term").round(4),
    }
