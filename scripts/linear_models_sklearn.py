"""Pre-throw linear models with multicollinearity removed: scikit-learn OLS and Lasso, train weeks 1-14, test 15-18.

Rows/targets as in scripts/baseline_linear.py (dx/dy displacement from the position at the throw, one row per
post-throw frame). Candidate columns come from the pre-throw screening `keep` features: `t`, each numeric feature
centered on its train mean and its interaction with `t` (`*_x_t`), sin/cos of angles, one-hot positions.

Per target, on train only:
1. Correlation filter: rank candidates by |corr| with the target; keep a candidate only if its |corr| with every
   already-kept column is <= MAX_ABS_CORR and all kept columns stay below MAX_VIF.
2. OLS (`LinearRegression`) on the kept columns.
3. Lasso on the standardized kept columns. The penalty is chosen with forward-chaining week folds (fit on earlier
   weeks, validate on the next two; selection and scaling redone per fold), using the 1-standard-error rule.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.linear_model import Lasso, LinearRegression, lasso_path
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_linear import ANGLES, TARGETS, euclid_rmse, load_rows, regression_report  # noqa: E402
from feature_screening import REPORTS  # noqa: E402

OUT = REPORTS / "linear_sklearn"
MAX_ABS_CORR = 0.7
MAX_VIF = 5.0
CV_FOLDS = [(6, [7, 8]), (8, [9, 10]), (10, [11, 12]), (12, [13, 14])]  # (last fit week, validation weeks)
N_ALPHAS = 60
SEED = 0


def candidates(rows: pd.DataFrame, kept: list[str], is_train: np.ndarray) -> pd.DataFrame:
    numeric, dummies = {}, []
    for f in kept:
        if f == "t":
            continue
        if f in ANGLES:
            rad = np.deg2rad(rows[f].astype(float))
            numeric[f"sin_{f}"], numeric[f"cos_{f}"] = np.sin(rad), np.cos(rad)
        elif isinstance(rows[f].dtype, pd.CategoricalDtype):
            dummies.append(pd.get_dummies(rows[f], prefix=f, drop_first=True, dtype=float))
        else:
            numeric[f] = rows[f].astype(float)
    num = pd.DataFrame(numeric)
    num = num - num[is_train].mean()
    t = rows["t"].astype(float)
    X = pd.concat([t.rename("t"), num, num.mul(t, axis=0).add_suffix("_x_t"), *dummies], axis=1)
    return X.loc[:, X[is_train].std() > 0]


def vif_from_corr(corr: np.ndarray) -> np.ndarray:
    return np.diag(np.linalg.inv(corr))


def select(X: pd.DataFrame, y: pd.Series) -> tuple[list[str], pd.DataFrame]:
    X = X.loc[:, X.std() > 0]
    corr = np.corrcoef(np.column_stack([X.to_numpy(float), y.to_numpy(float)]), rowvar=False)
    cxx, cxy = corr[:-1, :-1], corr[:-1, -1]
    chosen, log = [], []
    for j in np.argsort(-np.abs(cxy)):
        decision = "kept"
        if chosen and np.abs(cxx[j, chosen]).max() > MAX_ABS_CORR:
            k = chosen[int(np.argmax(np.abs(cxx[j, chosen])))]
            decision = f"dropped: |r|={abs(cxx[j, k]):.2f} with {X.columns[k]}"
        elif chosen and vif_from_corr(cxx[np.ix_(chosen + [j], chosen + [j])]).max() > MAX_VIF:
            decision = f"dropped: VIF > {MAX_VIF:g}"
        else:
            chosen.append(j)
        log.append({"column": X.columns[j], "corr_with_target": cxy[j], "decision": decision})
    names = [X.columns[j] for j in chosen]
    vif = vif_from_corr(cxx[np.ix_(chosen, chosen)])
    log = pd.DataFrame(log)
    log["vif_in_kept_set"] = log["column"].map(dict(zip(names, vif)))
    return names, log


def fit_lasso(X: pd.DataFrame, y: pd.Series, weeks: np.ndarray, cols: list[str]):
    """Lasso on `cols` (selected on all train weeks); the penalty is tuned with forward-chaining week folds that
    redo the correlation/VIF selection and the scaling on each fold's fit weeks only."""
    scaler = StandardScaler().fit(X[cols])
    Z = scaler.transform(X[cols])
    alpha_max = np.abs(Z.T @ (y.to_numpy() - y.mean())).max() / len(y)
    alphas = np.geomspace(alpha_max, alpha_max * 1e-3, N_ALPHAS)

    fold_mse = []
    for last, val in CV_FOLDS:
        fit, va = weeks <= last, np.isin(weeks, val)
        fcols, _ = select(X[fit], y[fit])
        sc = StandardScaler().fit(X.loc[fit, fcols])
        y_fit = y[fit]
        _, path, _ = lasso_path(sc.transform(X.loc[fit, fcols]), y_fit - y_fit.mean(), alphas=alphas, max_iter=5000)
        pred = y_fit.mean() + sc.transform(X.loc[va, fcols]) @ path
        fold_mse.append(((y[va].to_numpy()[:, None] - pred) ** 2).mean(axis=0))
    fold_mse = np.array(fold_mse)
    mse, se = fold_mse.mean(axis=0), fold_mse.std(axis=0, ddof=1) / np.sqrt(len(CV_FOLDS))
    i_min = int(np.argmin(mse))
    alpha_1se = float(alphas[mse <= mse[i_min] + se[i_min]].max())

    model = Lasso(alpha=alpha_1se, max_iter=5000).fit(Z, y)
    coef = model.coef_ / scaler.scale_
    intercept = model.intercept_ - float(np.sum(coef * scaler.mean_))
    _, path, _ = lasso_path(Z, y - y.mean(), alphas=alphas, max_iter=5000)
    info = {"alphas": alphas, "mse": mse, "se": se, "alpha_min": float(alphas[i_min]), "alpha_1se": alpha_1se,
            "path": path, "columns": cols}
    return coef, intercept, info


def diagnostics(rows: pd.DataFrame, pred: np.ndarray, target: str, model: str, is_train: np.ndarray):
    rng = np.random.default_rng(SEED)
    fig, axes = plt.subplots(2, 5, figsize=(27, 10))
    for r, (split, mask) in enumerate([("train", is_train), ("test", ~is_train)]):
        y, p = rows.loc[mask, target].to_numpy(), pred[mask]
        res, t = y - p, rows.loc[mask, "t"].to_numpy()
        tag = f"{split} {target}"

        ax = axes[r, 0]
        ax.hexbin(y, p, gridsize=80, bins="log", mincnt=1, cmap="viridis")
        lim = [min(y.min(), p.min()), max(y.max(), p.max())]
        ax.plot(lim, lim, "r--", lw=1)
        ax.set(title=f"{tag}: actual vs predicted", xlabel="actual (yd)", ylabel="predicted (yd)")

        ax = axes[r, 1]
        bins = np.linspace(-6, 6, 121)
        ax.hist(np.clip(res, bins[0], bins[-1]), bins=bins, density=True, color="#1f77b4", alpha=0.8)
        ax.plot(bins, stats.norm.pdf(bins, res.mean(), res.std()), "r-", lw=1, label="normal, same mean/sd")
        ax.set(title=f"{tag}: residuals (clipped to ±6)", xlabel="actual − predicted (yd)", ylabel="density")
        ax.text(0.02, 0.95, f"mean {res.mean():.3f}\nsd {res.std():.3f}\nskew {stats.skew(res):.2f}\n"
                f"kurtosis {stats.kurtosis(res):.1f}", transform=ax.transAxes, va="top", fontsize=9)
        ax.legend(loc="upper right", fontsize=8)

        ax = axes[r, 2]
        ax.hexbin(p, res, gridsize=80, bins="log", mincnt=1, cmap="viridis")
        ax.axhline(0, color="r", ls="--", lw=1)
        ax.set(title=f"{tag}: residuals vs fitted", xlabel="predicted (yd)", ylabel="residual (yd)")

        ax = axes[r, 3]
        stats.probplot(rng.choice(res, size=min(20_000, len(res)), replace=False), dist="norm", plot=ax)
        ax.set(title=f"{tag}: normal Q-Q (20k sample)")

        ax = axes[r, 4]
        g = pd.DataFrame({"t": np.round(t, 1), "res": res}).groupby("t")["res"]
        m, s, n = g.mean(), g.std(), g.size()
        m, s = m[n >= 200], s[n >= 200]
        ax.plot(m.index, m.values, color="#1f77b4", label="mean residual")
        ax.fill_between(m.index, m - s, m + s, color="#1f77b4", alpha=0.2, label="±1 sd")
        ax.axhline(0, color="r", ls="--", lw=1)
        ax.set(title=f"{tag}: residual vs time since throw", xlabel="t (s)", ylabel="residual (yd)")
        ax.legend(fontsize=8)
    fig.suptitle(f"{model} — {target} diagnostics (pre-throw features)")
    fig.tight_layout()
    fig.savefig(OUT / f"diagnostics_{model.lower()}_{target}.png", dpi=90)
    plt.close(fig)


def plot_lasso(infos: dict):
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    for r, (target, info) in enumerate(infos.items()):
        la = np.log10(info["alphas"])
        ax = axes[r, 0]
        for j, col in enumerate(info["columns"]):
            ax.plot(la, info["path"][j], lw=1, label=col)
        ax.set(title=f"{target}: Lasso coefficient path (standardized)", xlabel="log10(alpha)", ylabel="coefficient")
        ax.legend(fontsize=7, ncol=2)
        ax = axes[r, 1]
        ax.errorbar(la, info["mse"], yerr=info["se"], fmt="o-", ms=3, lw=1, capsize=2)
        ax.set(title=f"{target}: forward-chaining week CV", xlabel="log10(alpha)", ylabel="validation MSE (yd²)")
        for a, c, lbl in [(info["alpha_min"], "gray", "min MSE"), (info["alpha_1se"], "r", "1-SE (used)")]:
            for x in (axes[r, 0], ax):
                x.axvline(np.log10(a), color=c, ls="--", lw=1, label=lbl if x is ax else None)
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "lasso_path.png", dpi=100)
    plt.close(fig)


def plot_by_week(rows: pd.DataFrame, preds: dict):
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, (pdx, pdy) in preds.items():
        by_week = rows.assign(pdx=pdx, pdy=pdy).groupby("week").apply(
            lambda d: euclid_rmse(d["target_dx"], d["target_dy"], d["pdx"], d["pdy"]), include_groups=False
        )
        ax.plot(by_week.index, by_week.values, marker="o", label=label)
    ax.axvspan(14.5, rows["week"].max() + 0.5, color="gray", alpha=0.15, label="test weeks")
    ax.set(title="Euclidean RMSE by week", xlabel="week", ylabel="RMSE (yd)", xticks=sorted(rows["week"].unique()))
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "rmse_by_week.png", dpi=100)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    rows = load_rows()
    is_train = (rows["split"] == "train").to_numpy()
    kept = pd.read_csv(REPORTS / "feature_screening_pre_throw_only.csv", index_col="feature").query("keep").index
    X = candidates(rows, kept.tolist(), is_train)
    assert not X.isna().any().any()
    weeks = rows.loc[is_train, "week"].to_numpy()

    records, coefs, selections, lasso_infos = [], [], [], {}
    preds = {"OLS": {}, "Lasso": {}}
    for target in TARGETS:
        y_tr = rows.loc[is_train, target]
        cols, log = select(X[is_train], y_tr)
        selections.append(log.assign(target=target))

        ols = LinearRegression().fit(X.loc[is_train, cols], y_tr)
        preds["OLS"][target] = ols.predict(X[cols])
        coef, intercept, lasso_infos[target] = fit_lasso(X[is_train], y_tr, weeks, cols)
        preds["Lasso"][target] = intercept + X[cols].to_numpy() @ coef

        for model, c, b in [("OLS", ols.coef_, ols.intercept_), ("Lasso", coef, intercept)]:
            coefs += [{"target": target, "model": model, "column": "intercept", "coef": b}]
            coefs += [{"target": target, "model": model, "column": n, "coef": v} for n, v in zip(cols, c)]
            k = int(np.sum(c != 0))
            for split, mask in [("train", is_train), ("test", ~is_train)]:
                rec = regression_report(rows.loc[mask, target].to_numpy(), preds[model][target][mask], k)
                records.append({"model": model, "target": target, "split": split, "n_features": k, **rec})
            diagnostics(rows, preds[model][target], target, model, is_train)

    euclid = {}
    for split, mask in [("train", is_train), ("test", ~is_train)]:
        r = rows[mask]
        euclid[split] = {m: euclid_rmse(r["target_dx"], r["target_dy"], p["target_dx"][mask], p["target_dy"][mask])
                         for m, p in preds.items()}
        euclid[split]["constant_velocity"] = euclid_rmse(
            r["target_dx"], r["target_dy"], r["baseline_cv_dx"], r["baseline_cv_dy"]
        )

    plot_lasso(lasso_infos)
    plot_by_week(rows, {m: (p["target_dx"], p["target_dy"]) for m, p in preds.items()}
                 | {"constant velocity": (rows["baseline_cv_dx"], rows["baseline_cv_dy"])})

    metrics = pd.DataFrame(records)
    metrics.round(4).to_csv(OUT / "metrics.csv", index=False)
    pd.DataFrame(euclid).round(4).to_csv(OUT / "euclid_rmse.csv")
    pd.DataFrame(coefs).pivot_table(index=["target", "column"], columns="model", values="coef", sort=False).round(
        5
    ).to_csv(OUT / "coefficients.csv")
    pd.concat(selections).round(4).to_csv(OUT / "feature_selection.csv", index=False)
    pd.DataFrame({t: {"alpha_min": i["alpha_min"], "alpha_1se": i["alpha_1se"]} for t, i in lasso_infos.items()}).to_csv(
        OUT / "lasso_alpha.csv"
    )

    pd.set_option("display.width", 220)
    print(pd.concat(selections).query("decision == 'kept'").round(3).to_string(index=False))
    print(pd.read_csv(OUT / "coefficients.csv").to_string(index=False))
    print(metrics.round(3).to_string(index=False))
    print(pd.DataFrame(euclid).round(3).to_string())
    print({t: (i["alpha_min"], i["alpha_1se"]) for t, i in lasso_infos.items()})


if __name__ == "__main__":
    main()
