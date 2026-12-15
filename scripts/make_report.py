"""Static report figures (Matplotlib + Seaborn) and Excel/Power BI-ready summary tables.

  python scripts/make_report.py
Writes reports/*.png and reports/summary_tables.xlsx (one sheet per table; open in Excel
or load into Power BI with Get Data > Excel).
"""
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import seaborn as sns  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src import anomaly, config, data, stats_analysis  # noqa: E402

OUT = config.ROOT / "reports"
BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#dddddd", "grid.color": "#eeeeee",
                                     "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                                     "axes.titlecolor": INK, "axes.titleweight": "bold"})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    df = data.load_clean()

    # 1. Arrest rate by crime type with 95% CI
    bt = stats_analysis.arrest_rate_by(df, "primary_type")
    bt = bt[bt["enough_data"]].head(12).sort_values("arrest_rate")
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hlines(bt["primary_type"], bt["ci_low"] * 100, bt["ci_high"] * 100, color="#bbbbbb", lw=2)
    ax.scatter(bt["arrest_rate"] * 100, bt["primary_type"], color=BLUE, s=45, zorder=3)
    ax.set(xlabel="Arrest rate (%) with 95% CI", ylabel="", title="Arrest rate by crime type")
    save(fig, "arrest_rate_by_type.png")

    # 2. Heatmap: crimes by hour and day of week
    pivot = df.pivot_table(index="day_of_week", columns="hour", values="id", aggfunc="count")
    pivot.index = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    sns.heatmap(pivot, cmap="Blues", cbar_kws={"label": "Crimes"}, ax=ax, linewidths=0.5, linecolor="white")
    ax.set(xlabel="Hour of day", ylabel="", title="When crimes are reported")
    ax.tick_params(axis="y", rotation=0)
    save(fig, "hour_by_weekday_heatmap.png")

    # 3. Monthly trend
    s = df.set_index("date").resample("MS")["id"].count()
    fig, ax = plt.subplots(figsize=(9, 3.6))
    ax.plot(s.index, s.values, color=BLUE, lw=2)
    ax.set(ylabel="Crimes per month", title="Monthly reported crimes")
    save(fig, "monthly_trend.png")

    # 4. Distribution of daily counts (why we used non-parametric tests)
    daily = df.groupby(df["date"].dt.date).size()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    sns.histplot(daily, bins=40, color=BLUE, ax=ax, edgecolor="white")
    ax.set(xlabel="Crimes per day", ylabel="Days", title="Distribution of daily crime counts")
    save(fig, "daily_count_distribution.png")

    # 5. Model calibration (if trained)
    if config.METRICS_PATH.exists():
        m = json.loads(config.METRICS_PATH.read_text())
        cal = pd.DataFrame(m["calibration_by_decile"])
        lim = max(cal["predicted"].max(), cal["actual"].max()) * 100
        fig, ax = plt.subplots(figsize=(4.8, 4.5))
        ax.plot([0, lim], [0, lim], ls="--", color="#bbbbbb")
        ax.plot(cal["predicted"] * 100, cal["actual"] * 100, marker="o", color=BLUE, lw=2)
        ax.set(xlabel="Predicted arrest rate (%)", ylabel="Actual arrest rate (%)", title="Model calibration")
        save(fig, "model_calibration.png")

    # Summary tables for Excel / Power BI
    with pd.ExcelWriter(OUT / "summary_tables.xlsx") as xw:
        stats_analysis.arrest_rate_by(df, "primary_type").to_excel(xw, sheet_name="arrest_by_type", index=False)
        stats_analysis.arrest_rate_by(df, "district").to_excel(xw, sheet_name="arrest_by_district", index=False)
        anomaly.risk_index(df).to_excel(xw, sheet_name="risk_index", index=False)
        s.rename("crimes").reset_index().to_excel(xw, sheet_name="monthly_counts", index=False)
    print(f"Wrote figures and summary_tables.xlsx to {OUT}")


if __name__ == "__main__":
    main()
