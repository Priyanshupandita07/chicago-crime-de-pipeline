"""Monthly crime-volume forecasting with Statsmodels SARIMA, validated against a seasonal-naive baseline."""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from statsmodels.stats.diagnostic import acorr_ljungbox
from statsmodels.tsa.statespace.sarimax import SARIMAX


def monthly_series(df: pd.DataFrame, crime_type: str | None = None) -> pd.Series:
    d = df if not crime_type else df[df["primary_type"] == crime_type]
    s = d.set_index("date").resample("MS")["id"].count()
    # drop the last month if it is incomplete
    last = d["date"].max()
    if last < (s.index[-1] + pd.offsets.MonthEnd(0) - pd.Timedelta(days=2)):
        s = s.iloc[:-1]
    return s.asfreq("MS").fillna(0)


def _fit(s: pd.Series):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(s, order=(1, 1, 1), seasonal_order=(0, 1, 1, 12),
                       enforce_stationarity=False, enforce_invertibility=False).fit(disp=False)


def mape(actual, pred) -> float:
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    mask = a > 0
    return float(np.mean(np.abs((a[mask] - p[mask]) / a[mask])) * 100)


def forecast(s: pd.Series, horizon: int = 6, holdout: int = 6) -> dict:
    if len(s) < 36:
        raise ValueError(f"Need at least 36 months for a seasonal model, got {len(s)}")

    # 1. Backtest on the last `holdout` months
    train, test = s.iloc[:-holdout], s.iloc[-holdout:]
    bt = _fit(train).get_forecast(holdout).predicted_mean
    naive = s.shift(12).iloc[-holdout:]          # same month last year
    model_mape, naive_mape = mape(test, bt), mape(test, naive)

    # 2. Refit on all data and forecast forward
    res = _fit(s)
    fc = res.get_forecast(horizon)
    ci = fc.conf_int(alpha=0.05)
    lb = acorr_ljungbox(res.resid.iloc[13:], lags=[12], return_df=True)

    return {
        "history": s,
        "backtest": pd.DataFrame({"actual": test, "model": bt, "seasonal_naive": naive}),
        "forecast": pd.DataFrame({"forecast": fc.predicted_mean,
                                  "lower_95": ci.iloc[:, 0].clip(lower=0), "upper_95": ci.iloc[:, 1]}),
        "metrics": {
            "model": "SARIMA(1,1,1)(0,1,1,12)",
            "months_of_history": len(s),
            "backtest_months": holdout,
            "model_mape_pct": round(model_mape, 2),
            "seasonal_naive_mape_pct": round(naive_mape, 2),
            "beats_baseline": bool(model_mape < naive_mape),
            "ljung_box_p_value": round(float(lb["lb_pvalue"].iloc[0]), 4),
            "residuals_look_random": bool(lb["lb_pvalue"].iloc[0] > 0.05),
            "aic": round(float(res.aic), 1),
        },
    }
