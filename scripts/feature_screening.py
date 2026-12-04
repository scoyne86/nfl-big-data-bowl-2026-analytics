"""XGBoost feature screening on the train split only (weeks 1-14). analytics_test.parquet is never read.

Target: post-throw displacement of each scored player from their position at the throw (dx, dy; standardized
coordinates), one row per post-throw frame. Features: only information available at the moment of the throw.
Models are fit on weeks 1-10 and importance is measured on held-out weeks 11-14 (time-based, no random sampling).
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import xgboost as xgb

ROOT = Path(__file__).resolve().parents[1]
TRAIN = ROOT / "data" / "processed" / "analytics_train.parquet"
REPORTS = ROOT / "reports"
PLAYER_PLAY = ["game_id", "play_id", "nfl_id"]
KEY = PLAYER_PLAY + ["frame_id"]
TEST_FIRST_WEEK = 15
VAL_FIRST_WEEK = 11
SEED = 0

# Recorded after the play (outcomes, post-play annotations): never used.
POST_PLAY = [
    "pass_result", "pass_length", "yards_gained", "pre_penalty_yards_gained", "penalty_yards",
    "play_nullified_by_penalty", "expected_points_added", "home_team_win_probability_added",
    "visitor_team_win_probability_added", "play_description", "route_of_targeted_receiver", "pass_location_type",
]
# Identifiers, constants, raw duplicates of derived features, and post-throw tracking itself.
IGNORED = [
    "game_id", "play_id", "nfl_id", "frame_id", "phase", "player_name", "player_to_predict", "week", "season",
    "game_date", "game_time_eastern", "home_team_abbr", "visitor_team_abbr", "possession_team", "defensive_team",
    "play_direction", "yardline_side", "yardline_number", "game_clock", "has_passer", "n_output_frames",
    "pre_snap_home_score", "pre_snap_visitor_score", "pre_snap_home_team_win_probability",
    "pre_snap_visitor_team_win_probability",
]
# Player state at the last pre-throw frame (plus 0.5 s earlier).
THROW_STATE = ["x", "y", "s", "a", "dir", "o", "vx", "vy"]
LAGGED = ["s", "vx", "vy"]
CONTEXT = [
    "player_side", "player_role", "position", "height_in", "weight_lb", "age", "los_x", "n_input_frames",
    "n_players", "n_players_to_predict", "quarter", "game_clock_seconds", "down", "yards_to_go", "offense_formation",
    "receiver_alignment", "play_action", "dropback_type", "dropback_distance", "defenders_in_the_box",
    "team_coverage_man_zone", "team_coverage_type", "expected_points",
]
DERIVED = ["x_rel_los", "score_diff", "poss_win_prob"]
# Ball landing spot and flight length: given in the competition input files, but they describe the pass after it is
# thrown, so they are screened as a separate feature group.
BALL_FLIGHT = [
    "ball_land_x", "ball_land_y", "ball_land_air_yards", "ball_land_in_field", "dx_ball_land", "dy_ball_land",
    "dist_ball_land", "num_frames_output",
]
HORIZON = ["t"]


def build_rows(df: pl.DataFrame) -> pl.DataFrame:
    covered = set(POST_PLAY + IGNORED + THROW_STATE + CONTEXT + BALL_FLIGHT + HORIZON)
    assert set(df.columns) <= covered, f"unclassified columns: {set(df.columns) - covered}"

    pre = df.filter((pl.col("phase") == "pre_throw") & pl.col("player_to_predict")).sort(KEY)
    at_throw = pre.group_by(PLAYER_PLAY).agg(
        [pl.col(c).last() for c in THROW_STATE + CONTEXT + BALL_FLIGHT if c != "num_frames_output"]
        + [pl.col("num_frames_output", "week", "home_team_abbr", "possession_team").last()]
        + [pl.col("pre_snap_home_score", "pre_snap_visitor_score", "pre_snap_home_team_win_probability").last()]
        + [pl.col(c).tail(6).first().alias(f"{c}_lag5") for c in LAGGED]
    )
    is_home = pl.col("home_team_abbr").cast(pl.String) == pl.col("possession_team").cast(pl.String)
    at_throw = at_throw.with_columns(
        x_rel_los=pl.col("x") - pl.col("los_x"),
        score_diff=pl.when(is_home)
        .then(pl.col("pre_snap_home_score") - pl.col("pre_snap_visitor_score"))
        .otherwise(pl.col("pre_snap_visitor_score") - pl.col("pre_snap_home_score")),
        poss_win_prob=pl.when(is_home)
        .then(pl.col("pre_snap_home_team_win_probability"))
        .otherwise(1 - pl.col("pre_snap_home_team_win_probability")),
    )
    post = df.filter(pl.col("phase") == "post_throw").select(PLAYER_PLAY + ["t", "x", "y"])
    rows = post.rename({"x": "x_post", "y": "y_post"}).join(at_throw, on=PLAYER_PLAY, how="inner")
    assert rows.height == post.height
    rows = rows.with_columns(
        target_dx=pl.col("x_post") - pl.col("x"),
        target_dy=pl.col("y_post") - pl.col("y"),
        baseline_cv_dx=pl.col("vx") * pl.col("t"),
        baseline_cv_dy=pl.col("vy") * pl.col("t"),
    )
    return rows.with_columns(pl.col(pl.Boolean).cast(pl.Int8))


def euclid_rmse(dx_true, dy_true, dx_pred, dy_pred) -> float:
    return float(np.sqrt(np.mean((dx_true - dx_pred) ** 2 + (dy_true - dy_pred) ** 2)))


def screen(rows: pd.DataFrame, features: list[str], name: str) -> tuple[pd.DataFrame, dict]:
    fit, val = rows[rows["week"] < VAL_FIRST_WEEK], rows[rows["week"] >= VAL_FIRST_WEEK].reset_index(drop=True)
    models, gain, shap = {}, {}, {}
    val_sample = val.sample(n=min(50_000, len(val)), random_state=SEED).reset_index(drop=True)
    for target in ["target_dx", "target_dy"]:
        model = xgb.XGBRegressor(
            n_estimators=2000, learning_rate=0.05, max_depth=7, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=20, tree_method="hist", enable_categorical=True, max_cat_to_onehot=1,
            early_stopping_rounds=50, eval_metric="rmse", random_state=SEED, n_jobs=-1,
        )
        model.fit(fit[features], fit[target], eval_set=[(val[features], val[target])], verbose=False)
        models[target] = model
        used = model.get_booster()[: model.best_iteration + 1]
        gain[target] = pd.Series(used.get_score(importance_type="total_gain"))
        contribs = model.get_booster().predict(
            xgb.DMatrix(val_sample[features], enable_categorical=True), pred_contribs=True,
            iteration_range=(0, model.best_iteration + 1),
        )
        shap[target] = pd.Series(np.abs(contribs[:, :-1]).mean(axis=0), index=features)

    def predict(x: pd.DataFrame):
        return models["target_dx"].predict(x), models["target_dy"].predict(x)

    pdx, pdy = predict(val_sample[features])
    base = euclid_rmse(val_sample["target_dx"], val_sample["target_dy"], pdx, pdy)
    rng = np.random.default_rng(SEED)
    perm = {}
    for f in features:
        shuffled = val_sample[features].copy()
        shuffled[f] = shuffled[f].iloc[rng.permutation(len(shuffled))].reset_index(drop=True)
        perm[f] = euclid_rmse(val_sample["target_dx"], val_sample["target_dy"], *predict(shuffled)) - base

    total_gain = (gain["target_dx"].reindex(features).fillna(0) + gain["target_dy"].reindex(features).fillna(0))
    table = pd.DataFrame(
        {
            "perm_rmse_increase_yd": pd.Series(perm),
            "mean_abs_shap_dx": shap["target_dx"],
            "mean_abs_shap_dy": shap["target_dy"],
            "gain_share": total_gain / total_gain.sum(),
        }
    ).sort_values("perm_rmse_increase_yd", ascending=False)
    table.index.name = "feature"
    table["keep"] = table["perm_rmse_increase_yd"] > 0.01

    vdx, vdy = val["target_dx"].to_numpy(), val["target_dy"].to_numpy()
    full_pdx, full_pdy = predict(val[features])
    metrics = {
        "feature_set": name,
        "n_features": len(features),
        "fit_weeks": [int(fit["week"].min()), int(fit["week"].max())],
        "val_weeks": [int(val["week"].min()), int(val["week"].max())],
        "fit_rows": len(fit),
        "val_rows": len(val),
        "best_iterations": {t: int(m.best_iteration) for t, m in models.items()},
        "val_rmse_yd": {
            "xgboost": round(euclid_rmse(vdx, vdy, full_pdx, full_pdy), 3),
            "constant_velocity": round(euclid_rmse(vdx, vdy, val["baseline_cv_dx"], val["baseline_cv_dy"]), 3),
            "stand_still": round(euclid_rmse(vdx, vdy, 0, 0), 3),
        },
        "n_keep": int(table["keep"].sum()),
    }
    return table, metrics


def main():
    REPORTS.mkdir(exist_ok=True)
    df = pl.read_parquet(TRAIN)
    assert df["week"].max() < TEST_FIRST_WEEK, "feature screening must only see train weeks"
    rows = build_rows(df).to_pandas()

    base = THROW_STATE + [f"{c}_lag5" for c in LAGGED] + CONTEXT + DERIVED + HORIZON
    assert not set(base + BALL_FLIGHT) & set(POST_PLAY)
    feature_sets = {"with_ball_flight": base + BALL_FLIGHT, "pre_throw_only": base}

    summary = []
    for name, features in feature_sets.items():
        table, metrics = screen(rows, features, name)
        table.round(4).to_csv(REPORTS / f"feature_screening_{name}.csv")
        summary.append(metrics)
        print(json.dumps(metrics, indent=2))
        print(table.round(4).to_string())
    summary_out = {
        "target": "post-throw (dx, dy) from position at throw, per post-throw frame, scored players",
        "excluded_post_play": POST_PLAY,
        "runs": summary,
    }
    (REPORTS / "feature_screening_summary.json").write_text(json.dumps(summary_out, indent=2))


if __name__ == "__main__":
    main()
