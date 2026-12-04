"""Pre-throw model comparison: Decision Tree, Random Forest, XGBoost, SVR (+ OLS reference), train weeks 1-14, test 15-18.

Rows/targets as in scripts/baseline_linear.py. Features are the full pre-throw candidate design from
scripts/linear_models_sklearn.py (screening `keep` features, centered, plus `*_x_t` interactions, sin/cos angles,
position dummies); multicollinearity is allowed. Hyperparameters that need tuning (tree depth, XGBoost rounds) are
chosen on train only: fit weeks 1-10, validate weeks 11-14, then refit on weeks 1-14. Kernel SVR is O(n²), so it is
fit on a fixed-seed subsample of the training rows and scored on the full train and test sets.
Output: reports/model_comparison/model_comparison.pdf plus metrics CSVs.
"""

import os
import sys
import textwrap
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xgboost as xgb
from joblib import Parallel, delayed
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_linear import TARGETS, euclid_rmse, load_rows, regression_report  # noqa: E402
from feature_screening import REPORTS, VAL_FIRST_WEEK  # noqa: E402
from linear_models_sklearn import candidates  # noqa: E402

OUT = REPORTS / "model_comparison"
SEED = 0
SVR_TRAIN_ROWS = 20_000
TREE_DEPTHS = [6, 8, 10, 12, 14, 16, 20]
LIMITS = {"target_dx": (-15, 45), "target_dy": (-30, 30)}
LABELS = {"target_dx": "dx (downfield, yd)", "target_dy": "dy (across field, yd)"}


def fit_ols(X, y, fit, val):
    return LinearRegression().fit(X, y), "all candidate columns"


def fit_tree(X, y, fit, val):
    scores = {}
    for d in TREE_DEPTHS:
        m = DecisionTreeRegressor(max_depth=d, min_samples_leaf=20, random_state=SEED).fit(X[fit], y[fit])
        scores[d] = root_mean_squared_error(y[val], m.predict(X[val]))
    best = min(scores, key=scores.get)
    model = DecisionTreeRegressor(max_depth=best, min_samples_leaf=20, random_state=SEED).fit(X, y)
    return model, f"max_depth={best} (val RMSE {scores[best]:.3f}), min_samples_leaf=20"


def fit_forest(X, y, fit, val):
    params = dict(n_estimators=150, min_samples_leaf=10, max_features=0.33, max_samples=0.5)
    model = RandomForestRegressor(**params, n_jobs=-1, random_state=SEED).fit(X, y)
    return model, ", ".join(f"{k}={v}" for k, v in params.items())


def fit_xgb(X, y, fit, val):
    params = dict(learning_rate=0.05, max_depth=7, subsample=0.8, colsample_bytree=0.8, min_child_weight=10)
    es = xgb.XGBRegressor(n_estimators=3000, early_stopping_rounds=50, eval_metric="rmse", tree_method="hist",
                          random_state=SEED, n_jobs=-1, **params)
    es.fit(X[fit], y[fit], eval_set=[(X[val], y[val])], verbose=False)
    n = es.best_iteration + 1
    model = xgb.XGBRegressor(n_estimators=n, tree_method="hist", random_state=SEED, n_jobs=-1, **params).fit(X, y)
    return model, f"n_estimators={n} (early-stopped on weeks 11-14), " + ", ".join(f"{k}={v}" for k, v in params.items())


def fit_svr(X, y, fit, val):
    idx = np.random.default_rng(SEED).choice(len(X), size=min(SVR_TRAIN_ROWS, len(X)), replace=False)
    model = make_pipeline(StandardScaler(), SVR(kernel="rbf", C=10.0, epsilon=0.1, gamma="scale", cache_size=4000))
    model.fit(X[idx], y[idx])
    return model, f"RBF, C=10, epsilon=0.1, fit on {len(idx):,} sampled train rows"


MODELS = {
    "OLS (reference)": fit_ols,
    "Decision Tree": fit_tree,
    "Random Forest": fit_forest,
    "XGBoost": fit_xgb,
    "SVR": fit_svr,
}


def predict(model, X):
    """Kernel SVR prediction is single-threaded, so split it across cores; other models predict directly."""
    if not isinstance(model, Pipeline):
        return model.predict(X)
    chunks = np.array_split(X, os.cpu_count() or 1)
    return np.concatenate(Parallel(n_jobs=-1)(delayed(model.predict)(c) for c in chunks))


def settings(notes, name, width):
    lines = []
    for target in TARGETS:
        lines += textwrap.wrap(f"{target.replace('target_', '')}: {notes[name][target]}", width,
                               subsequent_indent="    ")
    return lines


def hexpanel(ax, y, p, title, target):
    lo, hi = LIMITS[target]
    ax.hexbin(y, p, gridsize=70, bins="log", mincnt=1, cmap="viridis", extent=(lo, hi, lo, hi))
    ax.plot([lo, hi], [lo, hi], "r--", lw=1)
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xlabel=f"actual {LABELS[target]}", ylabel="predicted", title=title)
    ax.set_aspect("equal")
    ax.text(0.03, 0.97, f"R² {r2_score(y, p):.3f}\nRMSE {root_mean_squared_error(y, p):.2f} yd",
            transform=ax.transAxes, va="top", fontsize=9, bbox=dict(facecolor="white", alpha=0.8, lw=0))


def text_page(pdf, title, lines, table=None, col_labels=None):
    fig = plt.figure(figsize=(11, 8.5))
    fig.text(0.05, 0.95, title, fontsize=18, weight="bold", va="top")
    fig.text(0.05, 0.89, "\n".join(lines), fontsize=10, va="top", family="monospace")
    if table is not None:
        ax = fig.add_axes([0.05, 0.03, 0.9, 0.5])
        ax.axis("off")
        t = ax.table(cellText=table, colLabels=col_labels, loc="upper center", cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(9)
        t.scale(1, 1.35)
        for (r, _), cell in t.get_celld().items():
            if r == 0:
                cell.set_facecolor("#dbe5f1")
                cell.set_text_props(weight="bold")
    pdf.savefig(fig)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    is_train = (rows["split"] == "train").to_numpy()
    kept = pd.read_csv(REPORTS / "feature_screening_pre_throw_only.csv", index_col="feature").query("keep").index
    Xdf = candidates(rows, kept.tolist(), is_train)
    X = Xdf.to_numpy(np.float32)
    weeks = rows.loc[is_train, "week"].to_numpy()
    fit, val = weeks < VAL_FIRST_WEEK, weeks >= VAL_FIRST_WEEK

    preds, notes, records, timing = {}, {}, [], {}
    for name, fitter in MODELS.items():
        preds[name], notes[name] = {}, {}
        for target in TARGETS:
            y_tr = rows.loc[is_train, target].to_numpy()
            t0 = time.time()
            model, notes[name][target] = fitter(X[is_train], y_tr, fit, val)
            preds[name][target] = predict(model, X)
            timing[(name, target)] = time.time() - t0
            print(f"{name} / {target}: {notes[name][target]} [{timing[(name, target)]:.0f}s]", flush=True)
            for split, mask in [("train", is_train), ("test", ~is_train)]:
                rec = regression_report(rows.loc[mask, target].to_numpy(), preds[name][target][mask], X.shape[1])
                records.append({"model": name, "target": target, "split": split, **rec})

    euclid = {}
    for name, p in preds.items():
        euclid[name] = {s: euclid_rmse(rows.loc[m, "target_dx"], rows.loc[m, "target_dy"], p["target_dx"][m],
                                       p["target_dy"][m]) for s, m in [("train", is_train), ("test", ~is_train)]}
    euclid["Constant velocity"] = {
        s: euclid_rmse(rows.loc[m, "target_dx"], rows.loc[m, "target_dy"], rows.loc[m, "baseline_cv_dx"],
                       rows.loc[m, "baseline_cv_dy"]) for s, m in [("train", is_train), ("test", ~is_train)]
    }
    metrics = pd.DataFrame(records)
    metrics.round(4).to_csv(OUT / "metrics.csv", index=False)
    euclid = pd.DataFrame(euclid).T
    euclid.round(4).to_csv(OUT / "euclid_rmse.csv")

    with PdfPages(OUT / "model_comparison.pdf") as pdf:
        best = euclid.drop("Constant velocity")["test"].idxmin()
        text_page(pdf, "Pre-throw model comparison: post-throw player movement", [
            "Target: displacement (dx, dy) from the player's position at the throw, per post-throw frame (10 Hz).",
            "Split (time-based, no shuffling): train = weeks 1-14 (Sep 7 - Dec 11, 2023), "
            "test = weeks 15-18 (Dec 14 - Jan 7).",
            f"Rows: {is_train.sum():,} train / {(~is_train).sum():,} test.  "
            f"Features: {X.shape[1]} pre-throw columns (incl. x t interactions; collinear).",
            "Tuning on train only: fit weeks 1-10, validate weeks 11-14, refit on weeks 1-14.",
            "",
            "Overall error = Euclidean RMSE of (dx, dy) in yards:",
            *[f"  {n:<20} train {r.train:5.2f}   test {r.test:5.2f}" for n, r in euclid.iterrows()],
            "",
            f"Best on test: {best} ({euclid.loc[best, 'test']:.2f} yd).",
            "",
            "Model settings (tuned separately for dx and dy where noted):",
            *[line for n in MODELS for line in [f"  {n}"] + ["    " + s for s in settings(notes, n, 110)]],
            "",
            "Random Forest and SVR use fixed settings (not tuned). SVR is fit on a fixed-seed sample of train rows",
            "because kernel SVR does not scale to 430k rows; it is still scored on every train and test row.",
            "Train-split scores are in-sample, so the train/test gap shows how much each model overfits.",
        ])
        table = metrics.pivot_table(index=["model", "target"], columns="split", values=["R2", "RMSE", "MAE"],
                                    sort=False)
        cells = [[m, t.replace("target_", "")] + [f"{table.loc[(m, t), (k, s)]:.3f}" for k in ["R2", "RMSE", "MAE"]
                                                    for s in ["train", "test"]] for m, t in table.index]
        text_page(pdf, "Regression report by model, target and split", [
            "R² = explained variance;  RMSE / MAE in yards.  Same rows for every model."
        ], cells, ["Model", "Target", "R² train", "R² test", "RMSE train", "RMSE test", "MAE train", "MAE test"])

        fig, axes = plt.subplots(1, 2, figsize=(11, 8.5))
        e = euclid.sort_values("test")
        ypos = np.arange(len(e))
        axes[0].barh(ypos - 0.2, e["train"], 0.4, label="train (wk 1-14)", color="#7f9fc6")
        axes[0].barh(ypos + 0.2, e["test"], 0.4, label="test (wk 15-18)", color="#1f4e8c")
        for i, v in enumerate(e["test"]):
            axes[0].text(v + 0.03, i + 0.2, f"{v:.2f}", va="center", fontsize=9)
        axes[0].set(yticks=ypos, yticklabels=e.index, xlabel="Euclidean RMSE (yd)", title="Overall error")
        axes[0].invert_yaxis()
        axes[0].legend()
        for name, p in preds.items():
            by_week = rows.assign(pdx=p["target_dx"], pdy=p["target_dy"]).groupby("week").apply(
                lambda d: euclid_rmse(d["target_dx"], d["target_dy"], d["pdx"], d["pdy"]), include_groups=False)
            axes[1].plot(by_week.index, by_week.values, marker="o", ms=3, label=name)
        axes[1].axvspan(14.5, 18.5, color="gray", alpha=0.15, label="test weeks")
        axes[1].set(xlabel="week", ylabel="Euclidean RMSE (yd)", title="Error by week (weeks 1-14 in-sample)",
                    xticks=range(1, 19))
        axes[1].legend(fontsize=8)
        fig.suptitle("Model comparison", fontsize=16, weight="bold")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(len(preds), 4, figsize=(11, 2.9 * len(preds)))
        for r, (name, p) in enumerate(preds.items()):
            for c, (target, split, mask) in enumerate(
                    [(t, s, m) for t in TARGETS for s, m in [("train", is_train), ("test", ~is_train)]]):
                hexpanel(axes[r, c], rows.loc[mask, target].to_numpy(), p[target][mask],
                         f"{name}\n{target.replace('target_', '')} {split}", target)
                axes[r, c].xaxis.label.set_size(7)
                axes[r, c].yaxis.label.set_size(7)
        fig.suptitle("Actual vs predicted, all models (red line = perfect prediction)", fontsize=14, weight="bold")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        for name, p in preds.items():
            fig, axes = plt.subplots(2, 2, figsize=(11, 10))
            for r, target in enumerate(TARGETS):
                for c, (split, mask) in enumerate([("train (weeks 1-14)", is_train), ("test (weeks 15-18)", ~is_train)]):
                    hexpanel(axes[r, c], rows.loc[mask, target].to_numpy(), p[target][mask],
                             f"{target.replace('target_', '')} — {split}", target)
            fig.suptitle(f"{name}: actual vs predicted", fontsize=15, weight="bold")
            fig.text(0.5, 0.945, "\n".join(settings(notes, name, 120)), ha="center", va="top", fontsize=9)
            fig.tight_layout(rect=(0, 0, 1, 0.9))
            pdf.savefig(fig)
            plt.close(fig)

    pd.set_option("display.width", 200)
    print(metrics.round(3).to_string(index=False))
    print(euclid.round(3).to_string())


if __name__ == "__main__":
    main()
