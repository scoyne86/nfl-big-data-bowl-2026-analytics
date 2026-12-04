"""Baseline linear regression for post-throw player movement, fit on train (weeks 1-14), reported on train and test.

Same rows and targets as scripts/feature_screening.py: one row per post-throw frame of each scored player,
targets dx/dy = displacement from the player's position at the throw. Features are the screening `keep` features.
The model is linear in its parameters: each numeric feature enters on its own and multiplied by the horizon `t`
(so `vx * t` is available), angles enter as sin/cos, categoricals as one-hot. OLS standard errors are clustered
by game because frames of the same play are not independent.
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import scipy.linalg
import statsmodels.api as sm
from sklearn import metrics as skm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from feature_screening import REPORTS, ROOT, TEST_FIRST_WEEK, build_rows  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
FEATURE_SETS = ["with_ball_flight", "pre_throw_only"]
TARGETS = ["target_dx", "target_dy"]
ANGLES = {"dir", "o"}


def load_rows() -> pd.DataFrame:
    train = pl.read_parquet(PROCESSED / "analytics_train.parquet")
    test = pl.read_parquet(PROCESSED / "analytics_test.parquet")
    assert train["week"].max() < TEST_FIRST_WEEK <= test["week"].min()
    rows = pl.concat(
        [build_rows(train).with_columns(split=pl.lit("train")), build_rows(test).with_columns(split=pl.lit("test"))],
        how="vertical_relaxed",
    )
    return rows.to_pandas()


def design(rows: pd.DataFrame, kept: list[str]) -> pd.DataFrame:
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
    t = rows["t"].astype(float)
    X = pd.concat([t.rename("t"), num, num.mul(t, axis=0).add_suffix("_x_t"), *dummies], axis=1)
    return sm.add_constant(X)


def regression_report(y, pred, k: int) -> dict:
    n = len(y)
    r2 = skm.r2_score(y, pred)
    return {
        "n": n,
        "R2": r2,
        "adj_R2": 1 - (1 - r2) * (n - 1) / (n - k - 1),
        "RMSE": skm.root_mean_squared_error(y, pred),
        "MAE": skm.mean_absolute_error(y, pred),
        "MedAE": skm.median_absolute_error(y, pred),
        "max_error": skm.max_error(y, pred),
        "explained_var": skm.explained_variance_score(y, pred),
        "mean_residual": float(np.mean(y - pred)),
    }


def euclid_rmse(dx, dy, pdx, pdy) -> float:
    return float(np.sqrt(np.mean((dx - pdx) ** 2 + (dy - pdy) ** 2)))


def drop_collinear(X: pd.DataFrame, is_train: np.ndarray, tol: float = 1e-4) -> tuple[pd.DataFrame, list[str]]:
    """Drop columns that are (near-)exact linear combinations of others on train, e.g. dy_ball_land = ball_land_y - y.

    Uses pivoted QR on standardized columns; float32 rounding keeps exact identities slightly off zero, hence `tol`.
    """
    Z = X[is_train].to_numpy(dtype=float)
    scale, center = Z.std(axis=0), Z.mean(axis=0)
    is_const = scale == 0
    scale[is_const], center[is_const] = 1.0, 0.0
    _, R, piv = scipy.linalg.qr((Z - center) / scale, mode="economic", pivoting=True)
    diag = np.abs(np.diag(R))
    keep = sorted(piv[diag > tol * diag[0]])
    dropped = [c for i, c in enumerate(X.columns) if i not in set(keep)]
    return X.iloc[:, keep], dropped


def run(rows: pd.DataFrame, name: str) -> tuple[list[dict], dict]:
    kept = pd.read_csv(REPORTS / f"feature_screening_{name}.csv", index_col="feature").query("keep").index.tolist()
    X = design(rows, kept)
    is_train = (rows["split"] == "train").to_numpy()
    X = X.loc[:, (X[is_train].std() > 0) | (X.columns == "const")]
    assert not X.isna().any().any()
    X, dropped = drop_collinear(X, is_train)
    k = X.shape[1] - 1

    records, preds, summaries = [], {}, []
    for target in TARGETS:
        res = sm.OLS(rows.loc[is_train, target], X[is_train]).fit(
            cov_type="cluster", cov_kwds={"groups": rows.loc[is_train, "game_id"]}
        )
        summaries.append(
            f"===== {name} / {target} =====\nDropped as linear combinations of other columns: {dropped}\n"
            f"{res.summary().as_text()}\n"
        )
        preds[target] = res.predict(X)
        for split, mask in [("train", is_train), ("test", ~is_train)]:
            rec = regression_report(rows.loc[mask, target].to_numpy(), preds[target][mask].to_numpy(), k)
            records.append({"feature_set": name, "target": target, "split": split, "n_params": k + 1, **rec})
    (REPORTS / f"baseline_linear_ols_{name}.txt").write_text("\n".join(summaries))

    euclid = {}
    for split, mask in [("train", is_train), ("test", ~is_train)]:
        r = rows[mask]
        euclid[split] = {
            "linear": euclid_rmse(r["target_dx"], r["target_dy"], preds["target_dx"][mask], preds["target_dy"][mask]),
            "constant_velocity": euclid_rmse(r["target_dx"], r["target_dy"], r["baseline_cv_dx"], r["baseline_cv_dy"]),
        }
    plot(rows, preds, is_train, name)
    return records, euclid


def plot(rows: pd.DataFrame, preds: dict, is_train: np.ndarray, name: str):
    fig, axes = plt.subplots(2, 2, figsize=(11, 10))
    for col, (split, mask) in enumerate([("train", is_train), ("test", ~is_train)]):
        for row, target in enumerate(TARGETS):
            ax = axes[row, col]
            y, p = rows.loc[mask, target], preds[target][mask]
            ax.hexbin(y, p, gridsize=80, bins="log", mincnt=1, cmap="viridis")
            lim = [min(y.min(), p.min()), max(y.max(), p.max())]
            ax.plot(lim, lim, "r--", lw=1)
            ax.set_title(f"{split} {target}: R² {skm.r2_score(y, p):.3f}, RMSE {skm.root_mean_squared_error(y, p):.2f} yd")
            ax.set_xlabel("actual (yd)")
            ax.set_ylabel("predicted (yd)")
    fig.suptitle(f"Baseline linear regression ({name}): predicted vs actual")
    fig.tight_layout()
    fig.savefig(REPORTS / f"baseline_linear_{name}.png", dpi=110)
    plt.close(fig)


def main():
    rows = load_rows()
    records, euclid = [], {}
    for name in FEATURE_SETS:
        rec, euclid[name] = run(rows, name)
        records += rec
    table = pd.DataFrame(records)
    table.round(4).to_csv(REPORTS / "baseline_linear_metrics.csv", index=False)
    pd.set_option("display.width", 200)
    print(table.round(3).to_string(index=False))
    print(pd.DataFrame({(n, s): v for n, d in euclid.items() for s, v in d.items()}).round(3).to_string())
    pd.DataFrame({f"{n}_{s}": v for n, d in euclid.items() for s, v in d.items()}).round(4).to_csv(
        REPORTS / "baseline_linear_euclid_rmse.csv"
    )


if __name__ == "__main__":
    main()
