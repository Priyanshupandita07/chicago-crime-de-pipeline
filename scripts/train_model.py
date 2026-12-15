"""Train, tune (Optuna) and evaluate the arrest model; writes models/arrest_model.joblib + arrest_metrics.json.

  python scripts/train_model.py --trials 30
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import data, model  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--trials", type=int, default=30)
    p.add_argument("--max-train-rows", type=int, default=300_000)
    a = p.parse_args()

    t = time.time()
    df = data.load_clean()
    res = model.train_all(df, n_trials=a.trials, max_train_rows=a.max_train_rows)
    model.save(res)
    m = res.metrics
    print(f"Done in {time.time() - t:.0f}s | train {m['train_rows']:,} rows, test {m['test_rows']:,} rows "
          f"({m['test_period_start']} to {m['test_period_end']})")
    print(f"Random baseline PR-AUC: {m['pr_auc_random_baseline']}")
    print(f"Logistic regression:    {m['logistic_regression']}")
    print(f"Tuned gradient boosting:{m['gradient_boosting_tuned']}")
    s = m["stability"]
    print(f"Stability over {s['runs']} runs: ROC-AUC {s['roc_auc_mean']} ± {s['roc_auc_std']}, "
          f"PR-AUC {s['pr_auc_mean']} ± {s['pr_auc_std']}")
    print("Top features:", [f["feature"] for f in m["permutation_importance"][:4]])


if __name__ == "__main__":
    main()
