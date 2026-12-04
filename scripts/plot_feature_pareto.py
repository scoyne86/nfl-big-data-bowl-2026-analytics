"""Pareto charts of XGBoost permutation importance from scripts/feature_screening.py."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

REPORTS = Path(__file__).resolve().parents[1] / "reports"
RUNS = {"with_ball_flight": "With ball landing / flight length", "pre_throw_only": "Pre-throw info only"}
TOP_N = 20


def pareto(ax, table: pd.DataFrame, title: str):
    imp = table["perm_rmse_increase_yd"].clip(lower=0).sort_values(ascending=False)
    cum = imp.cumsum() / imp.sum()
    top, top_cum = imp.head(TOP_N), cum.head(TOP_N)
    keep = table.loc[top.index, "keep"]

    ax.bar(top.index, top.values, color=["#1f77b4" if k else "#b0b0b0" for k in keep])
    ax.set_ylabel("Validation RMSE increase when permuted (yd)")
    ax.set_title(f"{title}: top {TOP_N} of {len(imp)} features")
    ax.tick_params(axis="x", rotation=60)
    plt.setp(ax.get_xticklabels(), ha="right")

    ax2 = ax.twinx()
    ax2.plot(top.index, top_cum.values, color="#d62728", marker="o", ms=4)
    ax2.axhline(0.8, color="#d62728", ls="--", lw=0.8)
    ax2.yaxis.set_major_formatter(PercentFormatter(1.0))
    ax2.set_ylim(0, 1.05)
    ax2.set_ylabel("Cumulative share of importance")
    n80 = int((cum < 0.8).sum()) + 1
    ax2.annotate(f"80% reached with {n80} features", xy=(n80 - 1, cum.iloc[n80 - 1]), xytext=(n80 + 2, 0.6),
                 arrowprops={"arrowstyle": "->", "color": "#d62728"}, color="#d62728")


def main():
    fig, axes = plt.subplots(len(RUNS), 1, figsize=(13, 6 * len(RUNS)))
    for ax, (name, title) in zip(axes, RUNS.items()):
        pareto(ax, pd.read_csv(REPORTS / f"feature_screening_{name}.csv", index_col="feature"), title)
    fig.suptitle("XGBoost feature screening (train weeks 1-10, scored on weeks 11-14). Grey = below keep threshold",
                 y=0.995)
    fig.tight_layout()
    fig.savefig(REPORTS / "feature_pareto.png", dpi=130)


if __name__ == "__main__":
    main()
