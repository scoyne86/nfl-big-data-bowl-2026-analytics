"""Build analysis-ready parquet tables from the raw Big Data Bowl 2026 CSVs.

All coordinates are standardized so the offense always moves toward +x
(left-direction plays are rotated 180 degrees). Angles follow the raw
convention: 0 deg = +y, increasing clockwise, so vx = s*sin(dir), vy = s*cos(dir).
Tracking is 10 Hz; output frame 1 is 0.1 s after the last input frame.
"""

import json
from pathlib import Path

import polars as pl

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "114239_nfl_competition_files_published_analytics_final"
OUT = ROOT / "data" / "processed"

FIELD_X = 120.0
FIELD_Y = 53.3
FPS = 10
PLAY = ["game_id", "play_id"]
PLAYER_PLAY = PLAY + ["nfl_id"]
KEY = PLAYER_PLAY + ["frame_id"]
TEST_FIRST_WEEK = 15  # time-based split: weeks 1-14 train, 15-18 test


def week_from_path() -> pl.Expr:
    return pl.col("src").str.extract(r"_w(\d+)\.csv$").cast(pl.Int8).alias("week")


def flip_x(col: str) -> pl.Expr:
    return pl.when(pl.col("is_left")).then(FIELD_X - pl.col(col)).otherwise(pl.col(col)).alias(col)


def flip_y(col: str) -> pl.Expr:
    return pl.when(pl.col("is_left")).then(FIELD_Y - pl.col(col)).otherwise(pl.col(col)).alias(col)


def flip_angle(col: str) -> pl.Expr:
    return pl.when(pl.col("is_left")).then((pl.col(col) + 180) % 360).otherwise(pl.col(col)).alias(col)


def load_raw():
    inp = pl.read_csv(RAW / "train" / "input_2023_w*.csv", infer_schema_length=100_000, include_file_paths="src")
    out = pl.read_csv(RAW / "train" / "output_2023_w*.csv", include_file_paths="src")
    sup = pl.read_csv(RAW / "supplementary_data.csv", null_values=["NA", ""], infer_schema_length=None)
    return inp.with_columns(week_from_path()).drop("src"), out.with_columns(week_from_path()).drop("src"), sup


def build_supplementary(sup: pl.DataFrame) -> pl.DataFrame:
    clock = pl.col("game_clock").str.split(":")
    return (
        sup.rename({"visitor_team_win_probility_added": "visitor_team_win_probability_added"})
        .with_columns(
            pl.col("game_date").str.to_date("%m/%d/%Y"),
            pl.col("game_time_eastern").str.to_time("%H:%M:%S"),
            (clock.list.get(0).cast(pl.Int16) * 60 + clock.list.get(1).cast(pl.Int16)).alias("game_clock_seconds"),
            (pl.col("play_nullified_by_penalty") == "Y").alias("play_nullified_by_penalty"),
            pl.col("week").cast(pl.Int8),
        )
    )


def build_players(inp: pl.DataFrame) -> pl.DataFrame:
    hgt = pl.col("player_height").str.split("-")
    return (
        inp.select("nfl_id", "player_name", "player_height", "player_weight", "player_birth_date", "player_position")
        .unique("nfl_id")
        .with_columns(
            (hgt.list.get(0).cast(pl.Int16) * 12 + hgt.list.get(1).cast(pl.Int16)).alias("height_in"),
            pl.col("player_weight").cast(pl.Int16).alias("weight_lb"),
            pl.col("player_birth_date").str.to_date("%Y-%m-%d").alias("birth_date"),
            pl.col("player_position").cast(pl.Categorical).alias("position"),
        )
        .select("nfl_id", "player_name", "height_in", "weight_lb", "birth_date", "position")
        .sort("nfl_id")
    )


def build_plays(inp: pl.DataFrame, sup: pl.DataFrame) -> pl.DataFrame:
    per_play = inp.group_by(PLAY).agg(
        pl.col("week").first(),
        pl.col("play_direction").first(),
        pl.col("absolute_yardline_number").first().cast(pl.Float64).alias("los_x"),
        pl.col("ball_land_x").first(),
        pl.col("ball_land_y").first(),
        pl.col("frame_id").max().cast(pl.Int16).alias("n_input_frames"),
        pl.col("nfl_id").n_unique().cast(pl.Int8).alias("n_players"),
        pl.col("nfl_id").filter(pl.col("player_to_predict")).n_unique().cast(pl.Int8).alias("n_players_to_predict"),
        pl.col("num_frames_output").max().cast(pl.Int16).alias("n_output_frames"),
        (pl.col("player_role") == "Passer").any().alias("has_passer"),
    )
    per_play = (
        per_play.with_columns(is_left=pl.col("play_direction") == "left")
        .with_columns(flip_x("los_x"), flip_x("ball_land_x"), flip_y("ball_land_y"))
        .with_columns(
            (pl.col("ball_land_x").is_between(0, FIELD_X) & pl.col("ball_land_y").is_between(0, FIELD_Y)).alias(
                "ball_land_in_field"
            ),
            (pl.col("ball_land_x") - pl.col("los_x")).alias("ball_land_air_yards"),
        )
        .drop("is_left")
    )
    return per_play.join(sup.drop("week"), on=PLAY, how="left").sort(PLAY)


def build_player_play(inp: pl.DataFrame, players: pl.DataFrame, plays: pl.DataFrame) -> pl.DataFrame:
    pp = inp.select(
        PLAYER_PLAY + ["player_side", "player_role", "player_to_predict", "num_frames_output"]
    ).unique(PLAYER_PLAY)
    return (
        pp.join(plays.select(PLAY + ["game_date"]), on=PLAY, how="left")
        .join(players.select("nfl_id", "birth_date"), on="nfl_id", how="left")
        .with_columns(
            ((pl.col("game_date") - pl.col("birth_date")).dt.total_days() / 365.25).cast(pl.Float32).alias("age"),
            pl.col("player_side").cast(pl.Categorical),
            pl.col("player_role").cast(pl.Categorical),
            pl.col("num_frames_output").cast(pl.Int16),
        )
        .drop("game_date", "birth_date")
        .sort(PLAYER_PLAY)
    )


def build_tracking_input(inp: pl.DataFrame, plays: pl.DataFrame) -> pl.DataFrame:
    std = plays.select(PLAY + ["ball_land_x", "ball_land_y", "n_input_frames"])
    df = (
        inp.select(KEY + ["play_direction", "x", "y", "s", "a", "dir", "o"])
        .with_columns(is_left=pl.col("play_direction") == "left")
        .with_columns(flip_x("x"), flip_y("y"), flip_angle("dir"), flip_angle("o"))
        .join(std, on=PLAY, how="left")
    )
    rad = pl.col("dir").radians()
    return (
        df.with_columns(
            (pl.col("s") * rad.sin()).alias("vx"),
            (pl.col("s") * rad.cos()).alias("vy"),
            (pl.col("ball_land_x") - pl.col("x")).alias("dx_ball_land"),
            (pl.col("ball_land_y") - pl.col("y")).alias("dy_ball_land"),
            (pl.col("n_input_frames") - pl.col("frame_id")).cast(pl.Int16).alias("frames_before_throw"),
        )
        .with_columns(
            (pl.col("dx_ball_land") ** 2 + pl.col("dy_ball_land") ** 2).sqrt().alias("dist_ball_land"),
            ((pl.col("frame_id") - pl.col("n_input_frames")) / FPS).cast(pl.Float32).alias("t"),
        )
        .drop("play_direction", "is_left", "ball_land_x", "ball_land_y", "n_input_frames")
        .with_columns(pl.col("frame_id").cast(pl.Int16), pl.col(pl.Float64).cast(pl.Float32))
        .sort(KEY)
    )


def build_tracking_output(out: pl.DataFrame, plays: pl.DataFrame) -> pl.DataFrame:
    std = plays.select(PLAY + ["play_direction", "ball_land_x", "ball_land_y", "n_input_frames"])
    return (
        out.join(std, on=PLAY, how="left")
        .with_columns(is_left=pl.col("play_direction") == "left")
        .with_columns(flip_x("x"), flip_y("y"))
        .with_columns(
            (pl.col("ball_land_x") - pl.col("x")).alias("dx_ball_land"),
            (pl.col("ball_land_y") - pl.col("y")).alias("dy_ball_land"),
            (pl.col("n_input_frames") + pl.col("frame_id")).cast(pl.Int16).alias("frame_id_continuous"),
            (pl.col("frame_id") / FPS).cast(pl.Float32).alias("t"),
        )
        .with_columns((pl.col("dx_ball_land") ** 2 + pl.col("dy_ball_land") ** 2).sqrt().alias("dist_ball_land"))
        .drop("play_direction", "is_left", "ball_land_x", "ball_land_y", "n_input_frames")
        .with_columns(pl.col("frame_id").cast(pl.Int16), pl.col(pl.Float64).cast(pl.Float32))
        .sort(KEY)
    )


def build_tracking_full(trk_in: pl.DataFrame, trk_out: pl.DataFrame) -> pl.DataFrame:
    """One continuous trajectory per player-play: pre-throw (input) frames followed by post-throw (output) frames.

    Output data only has x/y, so post-throw vx/vy/s/dir/a are finite differences of position; o stays null.
    Players not scored (player_to_predict = False) have pre-throw frames only.
    """
    shared = ["t", "x", "y", "dx_ball_land", "dy_ball_land", "dist_ball_land"]
    pre = trk_in.select(KEY + shared + ["s", "a", "dir", "o", "vx", "vy"]).with_columns(phase=pl.lit("pre_throw"))
    post = (
        trk_out.select(PLAYER_PLAY + ["frame_id_continuous"] + shared)
        .rename({"frame_id_continuous": "frame_id"})
        .with_columns(phase=pl.lit("post_throw"))
    )
    is_post = pl.col("phase") == "post_throw"
    df = pl.concat([pre, post], how="diagonal_relaxed").sort(KEY)
    df = df.with_columns(
        pl.when(is_post).then(pl.col("x").diff().over(PLAYER_PLAY) * FPS).otherwise(pl.col("vx")).alias("vx"),
        pl.when(is_post).then(pl.col("y").diff().over(PLAYER_PLAY) * FPS).otherwise(pl.col("vy")).alias("vy"),
    )
    df = df.with_columns(
        pl.when(is_post).then((pl.col("vx") ** 2 + pl.col("vy") ** 2).sqrt()).otherwise(pl.col("s")).alias("s"),
        pl.when(is_post)
        .then(pl.arctan2(pl.col("vx"), pl.col("vy")).degrees() % 360)
        .otherwise(pl.col("dir"))
        .alias("dir"),
        pl.when(is_post)
        .then((pl.col("vx").diff() ** 2 + pl.col("vy").diff() ** 2).sqrt().over(PLAYER_PLAY) * FPS)
        .otherwise(pl.col("a"))
        .alias("a"),
    )
    return df.select(
        KEY + ["phase", "t", "x", "y", "s", "a", "dir", "o", "vx", "vy", "dx_ball_land", "dy_ball_land", "dist_ball_land"]
    ).with_columns(
        pl.col("phase").cast(pl.Enum(["pre_throw", "post_throw"])),
        pl.col("frame_id").cast(pl.Int16),
        pl.col(pl.Float64).cast(pl.Float32),
    )


def build_analytics(
    trk_full: pl.DataFrame, player_play: pl.DataFrame, players: pl.DataFrame, plays: pl.DataFrame
) -> pl.DataFrame:
    """Analytics-ready table: one row per player per frame (pre- and post-throw) with player, role and play context."""
    df = (
        trk_full.join(player_play, on=PLAYER_PLAY, how="left")
        .join(players.drop("birth_date"), on="nfl_id", how="left")
        .join(plays, on=PLAY, how="left")
    )
    assert df.height == trk_full.height
    for col in ["player_role", "position", "game_date", "los_x"]:
        assert df[col].null_count() == 0, f"unmatched join: {col} has nulls"
    return df.with_columns(pl.col(pl.String).exclude("play_description").cast(pl.Categorical))


def validate_full(trk_in: pl.DataFrame, trk_out: pl.DataFrame, trk_full: pl.DataFrame) -> dict:
    assert trk_full.height == trk_in.height + trk_out.height
    assert trk_full.select(KEY).is_duplicated().sum() == 0
    frames = trk_full.group_by(PLAYER_PLAY).agg(n=pl.len(), mx=pl.col("frame_id").max(), mn=pl.col("frame_id").min())
    assert frames.filter((pl.col("mn") != 1) | (pl.col("n") != pl.col("mx"))).height == 0, "gaps in combined frames"

    around_throw = (
        trk_full.filter(pl.col("t").is_between(-0.05, 0.15))
        .sort(KEY)
        .group_by(PLAYER_PLAY)
        .agg(pl.col("s").first().alias("s_last_pre"), pl.col("s").last().alias("s_first_post"), pl.len())
        .filter(pl.col("len") == 2)
    )
    jump = (around_throw["s_first_post"] - around_throw["s_last_pre"]).abs()
    assert jump.median() < 0.5, f"post-throw speed discontinuous at throw (median jump {jump.median():.2f} yd/s)"
    return {
        "tracking_full_rows": trk_full.height,
        "speed_jump_at_throw_yds_median": round(float(jump.median()), 3),
        "speed_jump_at_throw_yds_p95": round(float(jump.quantile(0.95)), 3),
    }


def validate(inp, out, sup, players, plays, player_play, trk_in, trk_out) -> dict:
    assert trk_in.height == inp.height and trk_out.height == out.height
    assert trk_in.select(KEY).is_duplicated().sum() == 0 and trk_out.select(KEY).is_duplicated().sum() == 0
    assert plays.select(PLAY).is_duplicated().sum() == 0
    assert player_play.select(PLAYER_PLAY).is_duplicated().sum() == 0
    assert players["nfl_id"].is_duplicated().sum() == 0
    assert plays["game_date"].null_count() == 0, "tracked play missing from supplementary_data"
    assert player_play["age"].null_count() == 0

    passer = trk_in.join(player_play.filter(pl.col("player_role") == "Passer").select(PLAYER_PLAY), on=PLAYER_PLAY)
    qb_behind_los = passer.filter(pl.col("frame_id") == 1).join(plays.select(PLAY + ["los_x"]), on=PLAY)
    qb_behind_los = (qb_behind_los["x"] < qb_behind_los["los_x"]).mean()
    assert qb_behind_los > 0.95, f"standardization looks wrong: only {qb_behind_los:.1%} of QBs behind LOS"

    pred = player_play.filter(pl.col("player_to_predict"))
    out_counts = trk_out.group_by(PLAYER_PLAY).len()
    assert pred.join(out_counts, on=PLAYER_PLAY).filter(pl.col("num_frames_output") != pl.col("len")).height == 0
    assert out_counts.height == pred.height

    return {
        "rows": {
            "players": players.height,
            "plays": plays.height,
            "player_play": player_play.height,
            "tracking_input": trk_in.height,
            "tracking_output": trk_out.height,
        },
        "supplementary_plays_without_tracking": sup.join(plays, on=PLAY, how="anti").height,
        "qb_behind_los_frame1_pct": round(float(qb_behind_los) * 100, 2),
        "flags": {
            "plays_without_passer": plays.filter(~pl.col("has_passer")).height,
            "plays_with_fewer_than_5_players": plays.filter(pl.col("n_players") < 5).height,
            "plays_ball_land_outside_field": plays.filter(~pl.col("ball_land_in_field")).height,
            "plays_nullified_by_penalty": plays.filter(pl.col("play_nullified_by_penalty")).height,
            "output_rows_outside_field": trk_out.filter(
                ~pl.col("x").is_between(0, FIELD_X) | ~pl.col("y").is_between(0, FIELD_Y)
            ).height,
            "input_rows_accel_gt_15": trk_in.filter(pl.col("a") > 15).height,
        },
        "nulls_in_plays": {k: v for k, v in plays.null_count().row(0, named=True).items() if v},
    }


def find_invalid_plays(inp: pl.DataFrame, min_players: int = 5) -> pl.DataFrame:
    return (
        inp.group_by(PLAY)
        .agg(
            has_passer=(pl.col("player_role") == "Passer").any(),
            n_players=pl.col("nfl_id").n_unique(),
        )
        .filter(~pl.col("has_passer") | (pl.col("n_players") < min_players))
        .sort(PLAY)
    )


def split_by_week(df: pl.DataFrame, test_first_week: int = TEST_FIRST_WEEK) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Time-based train/test split: all games before `test_first_week` train, the rest test. No random sampling."""
    train = df.filter(pl.col("week") < test_first_week)
    test = df.filter(pl.col("week") >= test_first_week)
    assert train.height + test.height == df.height
    assert train["game_date"].max() < test["game_date"].min(), "train and test overlap in time"
    assert train.select(PLAY).unique().join(test.select(PLAY).unique(), on=PLAY).height == 0

    def summary(d: pl.DataFrame) -> dict:
        return {
            "weeks": [int(d["week"].min()), int(d["week"].max())],
            "dates": [str(d["game_date"].min()), str(d["game_date"].max())],
            "games": d["game_id"].n_unique(),
            "plays": d.select(PLAY).n_unique(),
            "rows": d.height,
            "post_throw_rows": d.filter(pl.col("phase") == "post_throw").height,
        }

    return train, test, {"train": summary(train), "test": summary(test)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    inp, out, sup_raw = load_raw()
    invalid = find_invalid_plays(inp)
    inp = inp.join(invalid, on=PLAY, how="anti")
    out = out.join(invalid, on=PLAY, how="anti")
    sup = build_supplementary(sup_raw)
    players = build_players(inp)
    plays = build_plays(inp, sup)
    player_play = build_player_play(inp, players, plays)
    trk_in = build_tracking_input(inp, plays)
    trk_out = build_tracking_output(out, plays)

    trk_full = build_tracking_full(trk_in, trk_out)

    report = validate(inp, out, sup, players, plays, player_play, trk_in, trk_out)
    report.update(validate_full(trk_in, trk_out, trk_full))
    analytics = build_analytics(trk_full, player_play, players, plays)
    report["analytics_shape"] = list(analytics.shape)
    train, test, report["split"] = split_by_week(analytics)
    report["excluded_plays"] = invalid.to_dicts()

    tables = {
        "players": players,
        "plays": plays.with_columns(pl.col(pl.String).exclude("play_description").cast(pl.Categorical)),
        "player_play": player_play,
        "tracking_input": trk_in,
        "tracking_output": trk_out,
        "analytics": analytics,
        "analytics_train": train,
        "analytics_test": test,
        "supplementary": sup,
    }
    for name, df in tables.items():
        df.write_parquet(OUT / f"{name}.parquet", compression="zstd")
    (OUT / "data_quality.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
