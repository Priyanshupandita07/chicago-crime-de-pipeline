"""Arrest-likelihood classifier with scikit-learn, tuned with Optuna and checked for stability.

Question the model answers: given what is known when a crime is reported (type, place, time,
domestic flag, district), how likely is it to end in an arrest?

Design choices (see README "Model card"):
- Time-based split: train on older records, test on the most recent 20%. A random split would
  leak future patterns into training and overstate accuracy.
- `description` is excluded: some descriptions encode the outcome (e.g. narcotics possession
  is usually only recorded when someone is arrested), which would leak the label.
- Metric: average precision (PR-AUC), because arrests are the minority class.
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass

import joblib
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config

CATEGORICAL = ["primary_type", "location_description", "district"]
NUMERIC = ["hour", "month", "day_of_week", "is_weekend", "is_night", "is_domestic"]
TARGET = "is_arrested"


def time_split(df: pd.DataFrame, test_frac: float = 0.2):
    d = df.sort_values("date")
    cut = d["date"].quantile(1 - test_frac)
    train, test = d[d["date"] < cut], d[d["date"] >= cut]
    return train, test, cut


def feature_lists(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Drop `district` when the pipeline table doesn't have it yet (all -1)."""
    cats = [c for c in CATEGORICAL if not (c == "district" and not (df["district"] > 0).any())]
    return cats, list(NUMERIC)


def _prep_frame(df: pd.DataFrame, cats: list[str] | None = None, nums: list[str] | None = None) -> pd.DataFrame:
    cats = CATEGORICAL if cats is None else cats
    nums = NUMERIC if nums is None else nums
    X = df[cats + nums].copy()
    for c in cats:
        X[c] = X[c].astype(str)
    return X


def make_logreg(cats=CATEGORICAL, nums=NUMERIC) -> Pipeline:
    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=50), cats),
        ("num", StandardScaler(), nums),
    ])
    return Pipeline([("pre", pre), ("clf", LogisticRegression(max_iter=2000))])


def make_hgb(params: dict | None = None, seed: int = config.RANDOM_STATE,
             cats=CATEGORICAL, nums=NUMERIC) -> Pipeline:
    params = params or {}
    pre = ColumnTransformer([
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                               encoded_missing_value=-1, min_frequency=50), cats),
        ("num", "passthrough", nums),
    ])
    clf = HistGradientBoostingClassifier(
        categorical_features=list(range(len(cats))),
        random_state=seed, early_stopping=False, **params)
    return Pipeline([("pre", pre), ("clf", clf)])


def tune(train: pd.DataFrame, n_trials: int = 30, max_rows: int = 120_000,
         timeout: int | None = None, cats=CATEGORICAL, nums=NUMERIC) -> optuna.Study:
    d = train.sample(min(len(train), max_rows), random_state=config.RANDOM_STATE)
    X, y = _prep_frame(d, cats, nums), d[TARGET].values
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=config.RANDOM_STATE)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.3, log=True),
            "max_iter": trial.suggest_int("max_iter", 100, 500, step=50),
            "max_leaf_nodes": trial.suggest_int("max_leaf_nodes", 15, 127),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 20, 300),
            "l2_regularization": trial.suggest_float("l2_regularization", 1e-3, 10.0, log=True),
        }
        return cross_val_score(make_hgb(params, cats=cats, nums=nums), X, y, cv=cv,
                               scoring="average_precision").mean()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=config.RANDOM_STATE))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, show_progress_bar=False)
    return study


def best_threshold(y_true, proba) -> float:
    """Threshold that maximises F1 (chosen on training data, then frozen for the test set)."""
    grid = np.linspace(0.05, 0.95, 91)
    return float(grid[np.argmax([f1_score(y_true, proba >= t, zero_division=0) for t in grid])])


def evaluate(y, proba, threshold: float) -> dict:
    pred = proba >= threshold
    return {
        "roc_auc": roc_auc_score(y, proba),
        "pr_auc": average_precision_score(y, proba),
        "brier": brier_score_loss(y, proba),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }


def stability(train, test, params: dict, seeds=(0, 1, 2, 3, 4), frac: float = 0.8,
              cats=CATEGORICAL, nums=NUMERIC) -> pd.DataFrame:
    """Retrain on different 80% subsamples with different seeds; report the spread of test metrics."""
    rows = []
    Xte, yte = _prep_frame(test, cats, nums), test[TARGET].values
    for s in seeds:
        tr = train.sample(frac=frac, random_state=s)
        Xtr = _prep_frame(tr, cats, nums)
        m = make_hgb(params, seed=s, cats=cats, nums=nums).fit(Xtr, tr[TARGET].values)
        thr = best_threshold(tr[TARGET].values, m.predict_proba(Xtr)[:, 1])
        rows.append({"seed": s, **evaluate(yte, m.predict_proba(Xte)[:, 1], thr)})
    return pd.DataFrame(rows)


@dataclass
class TrainResult:
    model: Pipeline
    metrics: dict


def train_all(df: pd.DataFrame, n_trials: int = 30, max_train_rows: int = 300_000) -> TrainResult:
    train, test, cut = time_split(df)
    if len(train) > max_train_rows:
        train = train.sample(max_train_rows, random_state=config.RANDOM_STATE)
    cats, nums = feature_lists(df)
    feats = cats + nums
    Xtr, ytr = _prep_frame(train, cats, nums), train[TARGET].values
    Xte, yte = _prep_frame(test, cats, nums), test[TARGET].values

    # Baselines
    base_rate = float(ytr.mean())
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        lr = make_logreg(cats, nums).fit(Xtr, ytr)
    lr_thr = best_threshold(ytr, lr.predict_proba(Xtr)[:, 1])
    lr_metrics = evaluate(yte, lr.predict_proba(Xte)[:, 1], lr_thr)

    # Tuned gradient boosting
    study = tune(train, n_trials=n_trials, cats=cats, nums=nums)
    best = make_hgb(study.best_params, cats=cats, nums=nums).fit(Xtr, ytr)
    thr = best_threshold(ytr, best.predict_proba(Xtr)[:, 1])
    proba = best.predict_proba(Xte)[:, 1]
    hgb_metrics = evaluate(yte, proba, thr)

    stab = stability(train, test, study.best_params, cats=cats, nums=nums)

    sample = test.sample(min(len(test), 20_000), random_state=config.RANDOM_STATE)
    pi = permutation_importance(best, _prep_frame(sample, cats, nums), sample[TARGET].values,
                                scoring="average_precision", n_repeats=5,
                                random_state=config.RANDOM_STATE)
    importance = (pd.DataFrame({"feature": feats, "importance": pi.importances_mean,
                                "std": pi.importances_std})
                  .sort_values("importance", ascending=False))

    # Calibration-in-the-large by decile, so we can say whether "30%" really means ~30%
    dec = pd.DataFrame({"p": proba, "y": yte})
    dec["bin"] = pd.qcut(dec["p"], 10, labels=False, duplicates="drop")
    calib = dec.groupby("bin").agg(predicted=("p", "mean"), actual=("y", "mean")).round(4)

    r4 = lambda d: {k: round(float(v), 4) for k, v in d.items()}  # noqa: E731
    metrics = {
        "train_rows": len(train), "test_rows": len(test),
        "test_period_start": str(cut.date()), "test_period_end": str(test["date"].max().date()),
        "arrest_rate_train": round(base_rate, 4), "arrest_rate_test": round(float(yte.mean()), 4),
        "pr_auc_random_baseline": round(float(yte.mean()), 4),
        "logistic_regression": r4(lr_metrics),
        "gradient_boosting_tuned": r4(hgb_metrics),
        "threshold": round(thr, 3),
        "optuna": {"n_trials": len(study.trials), "best_cv_pr_auc": round(study.best_value, 4),
                   "best_params": {k: (round(v, 5) if isinstance(v, float) else v)
                                   for k, v in study.best_params.items()}},
        "stability": {
            "runs": len(stab),
            **{f"{m}_mean": round(float(stab[m].mean()), 4) for m in ["roc_auc", "pr_auc", "f1"]},
            **{f"{m}_std": round(float(stab[m].std()), 4) for m in ["roc_auc", "pr_auc", "f1"]},
            "per_run": stab.round(4).to_dict(orient="records"),
        },
        "permutation_importance": importance.round(5).to_dict(orient="records"),
        "calibration_by_decile": calib.reset_index().to_dict(orient="records"),
        "features": feats,
        "categorical_features": cats,
        "excluded_features": {"description": "can encode the outcome (label leakage)",
                              "community_area": "mostly duplicated by district; kept out to limit noise"},
    }
    return TrainResult(best, metrics)


def save(result: TrainResult) -> None:
    config.MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(result.model, config.MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps(result.metrics, indent=2))


def load():
    if not config.MODEL_PATH.exists():
        return None, None
    return joblib.load(config.MODEL_PATH), json.loads(config.METRICS_PATH.read_text())


def predict_one(model: Pipeline, metrics: dict, **features) -> float:
    cats = metrics.get("categorical_features", CATEGORICAL)
    nums = [f for f in metrics["features"] if f not in cats]
    return float(model.predict_proba(_prep_frame(pd.DataFrame([features]), cats, nums))[0, 1])
