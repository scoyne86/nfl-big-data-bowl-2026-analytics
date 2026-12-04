"""Variance inflation factors for the baseline linear regression features (train split only).

VIF_j = 1 / (1 - R²_j) from regressing column j on all other columns with an intercept, computed as the diagonal of
the inverse correlation matrix. Two views per feature set: main effects only, and the full model design (main
effects + `x_t` interactions + dummies) after the collinear-column drop used in scripts/baseline_linear.py.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baseline_linear import FEATURE_SETS, design, drop_collinear, load_rows  # noqa: E402
from feature_screening import REPORTS  # noqa: E402


def vif(X: pd.DataFrame) -> pd.Series:
    corr = np.corrcoef(X.to_numpy(dtype=float), rowvar=False)
    return pd.Series(np.diag(np.linalg.pinv(corr)), index=X.columns)


def main():
    rows = load_rows()
    is_train = (rows["split"] == "train").to_numpy()
    out = []
    for name in FEATURE_SETS:
        kept = pd.read_csv(REPORTS / f"feature_screening_{name}.csv", index_col="feature").query("keep").index.tolist()
        X = design(rows, kept)
        X = X.loc[:, (X[is_train].std() > 0) | (X.columns == "const")]
        X, dropped = drop_collinear(X, is_train)
        Xtr = X[is_train].drop(columns="const")
        full = vif(Xtr)
        main_cols = [c for c in Xtr.columns if not c.endswith("_x_t")]
        main_only = vif(Xtr[main_cols])
        table = pd.DataFrame({"vif_main_effects": main_only, "vif_full_design": full})
        table["term"] = np.where(table.index.str.endswith("_x_t"), "interaction with t", "main effect")
        table["feature_set"] = name
        out.append(table.reset_index(names="column"))
        for c in dropped:
            out.append(pd.DataFrame([{"column": c, "term": "dropped (exact collinearity)", "feature_set": name}]))
    result = pd.concat(out, ignore_index=True)
    result = result[["feature_set", "column", "term", "vif_main_effects", "vif_full_design"]]
    result.round(2).to_csv(REPORTS / "vif.csv", index=False)
    pd.set_option("display.width", 200)
    print(result.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
