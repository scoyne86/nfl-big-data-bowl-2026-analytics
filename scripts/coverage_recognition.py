"""Coverage recognition from top-down field images, with a strict time-based split.

One sample per play. Each play is drawn on a one-yard grid around the line of scrimmage
(12 yd behind it to 36 yd beyond it, full field width) at the snap (first tracked frame) and at
the throw (last pre-throw frame). Channels per frame: offense and defense occupancy plus their
vx/vy, drawn as Gaussian blobs (sigma 1 yd). A small CNN predicts `team_coverage_type`; man/zone
follows from the coverage label. Only pre-throw tracking is used.

Epochs are chosen on weeks 1-10 vs 11-14; the model is refit on weeks 1-14 and scored on 15-18.
An XGBoost model on hand-built alignment features is the non-image baseline.
"""

import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import polars as pl
import torch
import xgboost as xgb
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
OUT = ROOT / "reports" / "coverage"
TEST_FIRST_WEEK, VAL_FIRST_WEEK, SEED = 15, 11, 0
CLASSES = ["COVER_0_MAN", "COVER_1_MAN", "COVER_2_MAN", "COVER_2_ZONE", "COVER_3_ZONE", "COVER_4_ZONE", "COVER_6_ZONE"]
LABELS = [c.replace("COVER_", "Cover ").replace("_MAN", " Man").replace("_ZONE", " Zone") for c in CLASSES]
K = len(CLASSES)
IS_MAN = np.array([c.endswith("_MAN") for c in CLASSES])
X_MIN, X_MAX, NY, SIGMA, MID_Y = -12, 36, 54, 1.0, 26.65
NX = X_MAX - X_MIN
XC = np.arange(X_MIN, X_MAX, dtype=np.float32) + 0.5
YC = np.arange(NY, dtype=np.float32) + 0.5
CHANNELS = ["off", "def", "off_vx", "off_vy", "def_vx", "def_vy"]
VY = [3, 5, 9, 11]
MAX_EPOCHS, PATIENCE, BATCH = 30, 6, 128
COLS = ["game_id", "play_id", "nfl_id", "frame_id", "n_input_frames", "week", "player_side", "player_role",
        "x", "y", "vx", "vy", "los_x", "team_coverage_type", "defensive_team", "possession_team", "down", "yards_to_go"]


def load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    def scan(split):
        return (
            pl.scan_parquet(PROCESSED / f"analytics_{split}.parquet")
            .filter((pl.col("phase") == "pre_throw") & ((pl.col("frame_id") == 1) | (pl.col("frame_id") == pl.col("n_input_frames"))))
            .select(COLS)
            .with_columns(pl.col(pl.Categorical).cast(pl.String))
        )

    d = pl.concat([scan("train"), scan("test")]).filter(pl.col("team_coverage_type").is_in(CLASSES)).collect().to_pandas()
    plays = (
        d.groupby(["game_id", "play_id"], as_index=False)
        .agg(week=("week", "first"), coverage=("team_coverage_type", "first"), defensive_team=("defensive_team", "first"),
             possession_team=("possession_team", "first"), down=("down", "first"), yards_to_go=("yards_to_go", "first"))
        .sort_values(["week", "game_id", "play_id"], ignore_index=True)
    )
    plays["y"] = plays["coverage"].map({c: i for i, c in enumerate(CLASSES)}).astype(np.int64)
    d = d.merge(plays[["game_id", "play_id"]].reset_index(names="pidx"), on=["game_id", "play_id"])
    d["xr"] = d["x"] - d["los_x"]
    return plays, d[d["frame_id"] == 1].copy(), d[d["frame_id"] == d["n_input_frames"]].copy()


def frame_images(fr: pd.DataFrame, n: int) -> np.ndarray:
    fr = fr.sort_values("pidx")
    p, slot = fr["pidx"].to_numpy(), fr.groupby("pidx").cumcount().to_numpy()
    P = slot.max() + 1
    off = (fr["player_side"] == "Offense").to_numpy(np.float32)
    de = 1 - off
    vx, vy = fr["vx"].to_numpy(np.float32) / 5, fr["vy"].to_numpy(np.float32) / 5
    W = np.zeros((n, P, len(CHANNELS)), np.float32)
    W[p, slot] = np.stack([off, de, off * vx, off * vy, de * vx, de * vy], 1)
    GX = np.zeros((n, P, NX), np.float32)
    GY = np.zeros((n, P, NY), np.float32)
    GX[p, slot] = np.exp(-((fr["xr"].to_numpy(np.float32)[:, None] - XC) ** 2) / (2 * SIGMA**2))
    GY[p, slot] = np.exp(-((fr["y"].to_numpy(np.float32)[:, None] - YC) ** 2) / (2 * SIGMA**2))
    img = np.empty((n, len(CHANNELS), NY, NX), np.float16)
    for s in range(0, n, 1000):
        img[s : s + 1000] = np.einsum("bpc,bpi,bpj->bcij", W[s : s + 1000], GY[s : s + 1000], GX[s : s + 1000], optimize=True)
    return img


class Net(nn.Module):
    def __init__(self, c_in: int = 2 * len(CHANNELS)):
        super().__init__()

        def block(i, o):
            return [nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU()]

        self.features = nn.Sequential(
            *block(c_in, 32), *block(32, 32), nn.MaxPool2d(2),
            *block(32, 64), *block(64, 64), nn.MaxPool2d(2),
            *block(64, 128), nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(), nn.Dropout(0.5), nn.Linear(128 * (NY // 8) * (NX // 8), 128), nn.ReLU(), nn.Dropout(0.3), nn.Linear(128, K)
        )

    def forward(self, x):
        return self.head(self.features(x))


def flip(t: torch.Tensor) -> torch.Tensor:
    """Mirror across the field width; coverage labels are symmetric."""
    t = t.flip(2)
    t[:, VY] *= -1
    return t


def predict_cnn(net: Net, X: np.ndarray, idx: np.ndarray) -> np.ndarray:
    net.eval()
    out = []
    with torch.no_grad():
        for b in np.array_split(idx, max(1, len(idx) // 512)):
            t = torch.from_numpy(X[b].astype(np.float32))
            out.append(((net(t).softmax(1) + net(flip(t.clone())).softmax(1)) / 2).numpy())
    return np.concatenate(out)


def fit_cnn(X, y, fit, epochs, val=None):
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-3)
    freq = np.bincount(y[fit], minlength=K)
    w = torch.tensor((freq.max() / freq) ** 0.5, dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    hist, best, best_state = [], np.inf, None
    for ep in range(1, epochs + 1):
        net.train()
        for b in np.array_split(rng.permutation(fit), int(np.ceil(len(fit) / BATCH))):
            t = torch.from_numpy(X[b].astype(np.float32))
            m = torch.from_numpy(rng.random(len(b)) < 0.5)
            t[m] = flip(t[m])
            loss = loss_fn(net(t), torch.from_numpy(y[b]))
            opt.zero_grad()
            loss.backward()
            opt.step()
        if val is not None:
            p = predict_cnn(net, X, val)
            hist.append(dict(epoch=ep, val_log_loss=log_loss(y[val], p, labels=range(K)), val_accuracy=(p.argmax(1) == y[val]).mean()))
            print(f"  epoch {ep}: val log loss {hist[-1]['val_log_loss']:.4f}, accuracy {hist[-1]['val_accuracy']:.3f}", flush=True)
            if hist[-1]["val_log_loss"] < best:
                best = hist[-1]["val_log_loss"]
            elif ep - min(hist, key=lambda h: h["val_log_loss"])["epoch"] >= PATIENCE:
                break
    return net, pd.DataFrame(hist)


def tab_features(plays: pd.DataFrame, snap: pd.DataFrame, throw: pd.DataFrame) -> pd.DataFrame:
    """Order-invariant alignment features: defender depths/widths, cushions and man-tracking distances."""
    n, parts = len(plays), []
    nearest_at_snap = None
    for name, fr in (("snap", snap), ("throw", throw)):
        de = fr[fr["player_side"] == "Defense"].sort_values(["pidx", "xr"], ascending=[True, False])
        rc = fr[(fr["player_side"] == "Offense") & (fr["player_role"] != "Passer")]
        de = de.assign(r=de.groupby("pidx").cumcount(), w=(de["y"] - MID_Y).abs(), s=np.hypot(de["vx"], de["vy"]))
        f = de[de["r"] < 8].pivot(index="pidx", columns="r", values="xr").add_prefix("depth_")
        f = f.join(de[de["r"] < 2].pivot(index="pidx", columns="r", values="w").add_prefix("width_"))
        f["deep_split"] = de[de["r"] < 2].groupby("pidx")["y"].agg(lambda s: s.max() - s.min())
        g = de.groupby("pidx")
        f["n_def"], f["deep10"], f["deep15"] = g.size(), g["xr"].agg(lambda s: (s > 10).sum()), g["xr"].agg(lambda s: (s > 15).sum())
        f["def_speed"], f["def_vx"] = g["s"].mean(), g["vx"].mean()
        f["n_rec"] = rc.groupby("pidx").size()
        m = de[["pidx", "nfl_id", "xr", "y"]].merge(rc[["pidx", "nfl_id", "xr", "y"]], on="pidx", suffixes=("", "_r"))
        m["d"] = np.hypot(m["xr"] - m["xr_r"], m["y"] - m["y_r"])
        near = m.loc[m.groupby(["pidx", "nfl_id"])["d"].idxmin()]
        gn = near.groupby("pidx")["d"]
        f["cushion_mean"], f["cushion_med"], f["cushion_max"] = gn.mean(), gn.median(), gn.max()
        f["n_within_2"] = gn.agg(lambda s: (s < 2).sum())
        if name == "snap":
            nearest_at_snap = near[["pidx", "nfl_id", "nfl_id_r"]]
        else:
            same = nearest_at_snap.merge(m[["pidx", "nfl_id", "nfl_id_r", "d"]], on=["pidx", "nfl_id", "nfl_id_r"])
            gs = same.groupby("pidx")["d"]
            f["track_mean"], f["track_med"] = gs.mean(), gs.median()
            f["track_within_2"], f["track_within_4"] = gs.agg(lambda s: (s < 2).sum()), gs.agg(lambda s: (s < 4).sum())
        parts.append(f.add_prefix(f"{name}_"))
    return pd.concat(parts, axis=1).reindex(range(n))


def fit_xgb(F, y, fit, val):
    params = dict(objective="multi:softprob", num_class=K, learning_rate=0.05, max_depth=4, subsample=0.8,
                  colsample_bytree=0.8, min_child_weight=5, tree_method="hist", random_state=SEED, n_jobs=-1)
    es = xgb.XGBClassifier(n_estimators=3000, early_stopping_rounds=100, eval_metric="mlogloss", **params)
    es.fit(F.iloc[fit], y[fit], eval_set=[(F.iloc[val], y[val])], verbose=False)
    return es.best_iteration + 1, params


def scores(y, p) -> dict:
    pred = p.argmax(1)
    man_p = p[:, IS_MAN].sum(1) > 0.5
    return dict(
        accuracy=(pred == y).mean(),
        macro_f1=f1_score(y, pred, average="macro", labels=range(K)),
        top2_accuracy=(np.argsort(-p, 1)[:, :2] == y[:, None]).any(1).mean(),
        man_zone_accuracy=(man_p == IS_MAN[y]).mean(),
        log_loss=log_loss(y, p, labels=range(K)),
    )


def field_axes(ax, title):
    ax.set_xlim(0, 53.3)
    ax.set_ylim(X_MIN, X_MAX)
    ax.axhline(0, color="k", lw=0.8, ls="--")
    ax.set_xticks([])
    ax.set_yticks([-10, 0, 10, 20, 30])
    ax.set_title(title, fontsize=8)


def report(plays, snap, throw, X, P, hist, info, metrics, test):
    y = plays["y"].to_numpy()
    with PdfPages(OUT / "coverage_recognition.pdf") as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.05, 0.94, "Coverage recognition from tracking images", fontsize=18, weight="bold")
        lines = [
            "Task: predict the defense's coverage (7 classes) from where players are and how they move before the throw.",
            "Input: a top-down field picture at the snap and at the throw, 12 yd behind to 36 yd beyond the LOS, 1-yd pixels.",
            "        Channels: offense and defense positions plus their x/y velocities. No post-throw or post-play data.",
            f"Split: train weeks 1-{TEST_FIRST_WEEK - 1} ({(~test).sum():,} plays), test weeks {TEST_FIRST_WEEK}-18 ({test.sum():,} plays). "
            "No random sampling.",
            f"Tuning: epochs / boosting rounds chosen on weeks 1-{VAL_FIRST_WEEK - 1} vs {VAL_FIRST_WEEK}-{TEST_FIRST_WEEK - 1}, "
            f"then refit on weeks 1-{TEST_FIRST_WEEK - 1}.",
            f"CNN: 5 conv layers, mirrored-field augmentation, {info['cnn_epochs']} epochs. "
            f"XGBoost: {info['xgb_rounds']} rounds on {info['n_tab']} alignment features.",
            "Man/zone accuracy sums the predicted probability of the man coverages. Train scores are in-sample.",
            "Excluded: PREVENT (33 plays) and plays with no coverage label.",
        ]
        for i, s in enumerate(lines):
            fig.text(0.05, 0.87 - i * 0.035, s, fontsize=10)
        tbl = metrics.copy()
        for c in tbl.columns[2:]:
            tbl[c] = tbl[c].map("{:.3f}".format)
        ax = fig.add_axes([0.05, 0.05, 0.9, 0.48])
        ax.axis("off")
        t = ax.table(cellText=tbl.values, colLabels=tbl.columns, loc="upper center", cellLoc="center")
        t.auto_set_font_size(False)
        t.set_fontsize(10)
        t.scale(1, 1.6)
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(1, 2, figsize=(14, 6.5))
        for ax, m in zip(axes, ["CNN", "XGBoost"]):
            cm = confusion_matrix(y[test], P[m][test].argmax(1), labels=range(K), normalize="true")
            ax.imshow(cm, cmap="Blues", vmin=0, vmax=1)
            for i in range(K):
                for j in range(K):
                    ax.text(j, i, f"{cm[i, j]:.2f}", ha="center", va="center", fontsize=8, color="w" if cm[i, j] > 0.5 else "k")
            ax.set_xticks(range(K), LABELS, rotation=45, ha="right", fontsize=8)
            ax.set_yticks(range(K), LABELS, fontsize=8)
            ax.set_xlabel("Predicted")
            ax.set_ylabel("Actual")
            ax.set_title(f"{m}: test weeks {TEST_FIRST_WEEK}-18, row-normalised (recall on diagonal)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        train = ~test
        fig, axes = plt.subplots(2, K, figsize=(15, 8), sharey=True)
        for j in range(K):
            sel = train & (y == j)
            for i, (fr_name, ch) in enumerate([("snap", 1), ("throw", len(CHANNELS) + 1)]):
                img = X[sel, ch].astype(np.float32).mean(0)
                ax = axes[i, j]
                ax.imshow(img.T, origin="lower", extent=[0, NY, X_MIN, X_MAX], cmap="Reds", aspect="auto")
                field_axes(ax, f"{LABELS[j]} at {fr_name}\n(n={sel.sum():,})")
        axes[0, 0].set_ylabel("Yards beyond LOS")
        axes[1, 0].set_ylabel("Yards beyond LOS")
        fig.suptitle("Where defenders are, on average, for each coverage (train weeks; offense drives up the page)")
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        fig, axes = plt.subplots(1, 3, figsize=(16, 5))
        f1 = {m: f1_score(y[test], P[m][test].argmax(1), average=None, labels=range(K)) for m in ["CNN", "XGBoost"]}
        pos = np.arange(K)
        for k, m in enumerate(f1):
            axes[0].bar(pos + (k - 0.5) * 0.4, f1[m], 0.4, label=m)
        axes[0].set_xticks(pos, LABELS, rotation=45, ha="right")
        axes[0].set_ylabel("F1 (test)")
        axes[0].set_title("F1 by coverage, test weeks")
        axes[0].legend()
        wk = plays["week"].to_numpy()
        for m in ["CNN", "XGBoost", "Most common class"]:
            acc = [(P[m][wk == w].argmax(1) == y[wk == w]).mean() for w in range(1, 19)]
            axes[1].plot(range(1, 19), acc, marker="o", label=m)
        axes[1].axvspan(TEST_FIRST_WEEK - 0.5, 18.5, color="grey", alpha=0.15, label="test weeks")
        axes[1].set_xlabel("Week")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Accuracy by week (weeks 1-14 in-sample)")
        axes[1].legend(fontsize=8)
        axes[2].plot(hist["epoch"], hist["val_log_loss"], marker="o")
        axes[2].axvline(info["cnn_epochs"], color="r", ls="--", label=f"chosen: {info['cnn_epochs']}")
        axes[2].set_xlabel("Epoch")
        axes[2].set_ylabel(f"Log loss on weeks {VAL_FIRST_WEEK}-{TEST_FIRST_WEEK - 1}")
        axes[2].set_title("CNN epoch selection (fit weeks 1-10)")
        axes[2].legend()
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)

        misses = pd.read_csv(OUT / "confident_misses.csv").head(8)
        fig, axes = plt.subplots(2, 4, figsize=(15, 9))
        for ax, (_, r) in zip(axes.ravel(), misses.iterrows()):
            i = r["pidx"]
            for fr, filled in ((snap, False), (throw, True)):
                pp = fr[fr["pidx"] == i]
                for side, c in (("Offense", "tab:blue"), ("Defense", "tab:red")):
                    q = pp[pp["player_side"] == side]
                    ax.scatter(q["y"], q["xr"], s=25, c=c if filled else "none", edgecolors=c)
            a, b = snap[snap["pidx"] == i].set_index("nfl_id"), throw[throw["pidx"] == i].set_index("nfl_id")
            for pid in a.index.intersection(b.index):
                ax.plot([a.at[pid, "y"], b.at[pid, "y"]], [a.at[pid, "xr"], b.at[pid, "xr"]], color="grey", lw=0.6)
            field_axes(ax, f"{r['defensive_team']} D, wk {r['week']}, game {r['game_id']} play {r['play_id']}\n"
                           f"actual {r['actual']}, predicted {r['predicted']} ({r['prob']:.0%})")
        fig.suptitle("Most confident CNN misses on test weeks (hollow = snap, filled = throw; blue offense, red defense). "
                     "Candidates for disguised coverage or label noise.", fontsize=10)
        fig.tight_layout()
        pdf.savefig(fig)
        plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(os.cpu_count())
    plays, snap, throw = load()
    n, y, week = len(plays), plays["y"].to_numpy(), plays["week"].to_numpy()
    test = week >= TEST_FIRST_WEEK
    fit, val, train_idx, test_idx = [np.flatnonzero(m) for m in (week < VAL_FIRST_WEEK, (week >= VAL_FIRST_WEEK) & ~test, ~test, test)]
    print(f"{n:,} plays: fit {len(fit):,}, val {len(val):,}, train {len(train_idx):,}, test {len(test_idx):,}", flush=True)

    X = np.concatenate([frame_images(snap, n), frame_images(throw, n)], axis=1)
    print("images", X.shape, flush=True)

    P = {}
    freq = np.bincount(y[train_idx], minlength=K) / len(train_idx)
    P["Most common class"] = np.tile(freq, (n, 1))

    F = tab_features(plays, snap, throw)
    rounds, params = fit_xgb(F, y, fit, val)
    xm = xgb.XGBClassifier(n_estimators=rounds, **params).fit(F.iloc[train_idx], y[train_idx])
    P["XGBoost"] = xm.predict_proba(F)
    print(f"XGBoost rounds {rounds}, test accuracy {(P['XGBoost'][test].argmax(1) == y[test]).mean():.3f}", flush=True)

    hist_path = OUT / "cnn_epochs.csv"
    if {"--reuse-epochs", "--load-cnn"} & set(sys.argv) and hist_path.exists():
        hist = pd.read_csv(hist_path)
    else:
        print("CNN epoch selection", flush=True)
        _, hist = fit_cnn(X, y, fit, MAX_EPOCHS, val)
        hist.to_csv(hist_path, index=False, lineterminator="\n")
    epochs = int(hist.loc[hist["val_log_loss"].idxmin(), "epoch"])
    weights = OUT / "coverage_cnn.pt"
    if "--load-cnn" in sys.argv and weights.exists():
        net = Net()
        net.load_state_dict(torch.load(weights))
    else:
        print(f"CNN refit on weeks 1-{TEST_FIRST_WEEK - 1} for {epochs} epochs", flush=True)
        net, _ = fit_cnn(X, y, train_idx, epochs)
        torch.save(net.state_dict(), weights)
    P["CNN"] = predict_cnn(net, X, np.arange(n))

    rows = [dict(model=m, split=s, **scores(y[idx], P[m][idx]))
            for m in ["CNN", "XGBoost", "Most common class"] for s, idx in (("train", train_idx), ("test", test_idx))]
    metrics = pd.DataFrame(rows)
    metrics.to_csv(OUT / "metrics.csv", index=False, lineterminator="\n")
    print(metrics.round(3).to_string(index=False))
    for m in ["CNN", "XGBoost"]:
        rep = classification_report(y[test], P[m][test].argmax(1), labels=range(K), target_names=LABELS, output_dict=True, zero_division=0)
        rep["accuracy"] = {"f1-score": rep["accuracy"], "support": len(test_idx)}
        pd.DataFrame(rep).T.to_csv(OUT / f"class_report_{m.lower()}.csv", lineterminator="\n")
        print(m, "\n", classification_report(y[test], P[m][test].argmax(1), labels=range(K), target_names=LABELS, zero_division=0))
    pd.Series(xm.get_booster().get_score(importance_type="gain")).sort_values(ascending=False).rename("gain").to_csv(
        OUT / "xgb_feature_gain.csv", lineterminator="\n")

    pred = P["CNN"].argmax(1)
    out = plays[["game_id", "play_id", "week", "defensive_team", "possession_team", "down", "yards_to_go"]].assign(
        pidx=np.arange(n), actual=[LABELS[i] for i in y], predicted=[LABELS[i] for i in pred], prob=P["CNN"].max(1),
        prob_actual=P["CNN"][np.arange(n), y])
    out[test].to_csv(OUT / "test_predictions.csv", index=False, lineterminator="\n")
    out[test & (pred != y)].sort_values("prob", ascending=False).to_csv(OUT / "confident_misses.csv", index=False, lineterminator="\n")

    info = dict(cnn_epochs=epochs, xgb_rounds=rounds, n_tab=F.shape[1])
    report(plays, snap, throw, X, P, hist, info, metrics, test)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
