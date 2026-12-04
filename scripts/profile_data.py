from pathlib import Path

import polars as pl

RAW = Path(__file__).resolve().parents[1] / "114239_nfl_competition_files_published_analytics_final"
KEY = ["game_id", "play_id", "nfl_id", "frame_id"]
PLAY = ["game_id", "play_id"]

pl.Config.set_tbl_rows(50)
pl.Config.set_tbl_cols(30)
pl.Config.set_tbl_width_chars(200)

inp = pl.read_csv(RAW / "train" / "input_2023_w*.csv", infer_schema_length=100_000, include_file_paths="src")
out = pl.read_csv(RAW / "train" / "output_2023_w*.csv", include_file_paths="src")
sup = pl.read_csv(RAW / "supplementary_data.csv", null_values=["NA", ""], infer_schema_length=None)

print("== shapes")
print("input", inp.shape, "output", out.shape, "supp", sup.shape)
print("\n== input schema"); print(inp.schema)
print("\n== supp schema"); print(sup.schema)

print("\n== input nulls"); print(inp.null_count())
print("\n== output nulls"); print(out.null_count())
print("\n== supp nulls"); print(sup.null_count().transpose(include_header=True).filter(pl.col("column_0") > 0))

print("\n== input describe"); print(inp.drop("src").describe())
print("\n== output describe"); print(out.drop("src").describe())

print("\n== key uniqueness")
print("input dup keys:", inp.select(KEY).is_duplicated().sum())
print("output dup keys:", out.select(KEY).is_duplicated().sum())
print("supp dup plays:", sup.select(PLAY).is_duplicated().sum())

print("\n== plays")
ip = inp.select(PLAY).unique(); op = out.select(PLAY).unique(); sp = sup.select(PLAY).unique()
print("input plays", ip.height, "output plays", op.height, "supp plays", sp.height)
print("input plays not in supp", ip.join(sp, on=PLAY, how="anti").height)
print("supp plays not in input", sp.join(ip, on=PLAY, how="anti").height)
print("output plays not in input", op.join(ip, on=PLAY, how="anti").height)

print("\n== categoricals")
for c in ["player_to_predict", "play_direction", "player_side", "player_role", "player_position", "player_height"]:
    print(inp[c].value_counts().sort("count", descending=True).head(40))

print("\n== play-level constants (n plays with >1 distinct value)")
for c in ["play_direction", "absolute_yardline_number", "ball_land_x", "ball_land_y"]:
    print(c, inp.group_by(PLAY).agg(pl.col(c).n_unique()).filter(pl.col(c) > 1).height)

print("\n== player-level constants (n players with >1 distinct value)")
for c in ["player_name", "player_height", "player_weight", "player_birth_date", "player_position"]:
    print(c, inp.group_by("nfl_id").agg(pl.col(c).n_unique()).filter(pl.col(c) > 1).height)

print("\n== player-play constants")
for c in ["player_to_predict", "player_side", "player_role", "num_frames_output"]:
    print(c, inp.group_by(PLAY + ["nfl_id"]).agg(pl.col(c).n_unique()).filter(pl.col(c) > 1).height)

print("\n== frames")
fr = inp.group_by(PLAY + ["nfl_id"]).agg(n=pl.len(), mn=pl.col("frame_id").min(), mx=pl.col("frame_id").max())
print("input frames per player-play"); print(fr.select("n", "mn", "mx").describe())
print("input gaps (n != max-min+1):", fr.filter(pl.col("n") != pl.col("mx") - pl.col("mn") + 1).height)
print("input frame count differs across players in play:",
      fr.group_by(PLAY).agg(pl.col("n").n_unique()).filter(pl.col("n") > 1).height)

ofr = out.group_by(PLAY + ["nfl_id"]).agg(n=pl.len(), mn=pl.col("frame_id").min(), mx=pl.col("frame_id").max())
print("output frames per player-play"); print(ofr.select("n", "mn", "mx").describe())
print("output gaps:", ofr.filter(pl.col("n") != pl.col("mx") - pl.col("mn") + 1).height)

ppl = inp.select(PLAY + ["nfl_id", "player_to_predict", "num_frames_output"]).unique()
j = ofr.join(ppl, on=PLAY + ["nfl_id"], how="left")
print("output player-plays missing from input:", j.filter(pl.col("num_frames_output").is_null()).height)
print("output player_to_predict counts:"); print(j["player_to_predict"].value_counts())
print("num_frames_output != output n:", j.filter(pl.col("num_frames_output") != pl.col("n")).height)
pred = ppl.filter(pl.col("player_to_predict"))
print("predict player-plays", pred.height, "with output", pred.join(ofr, on=PLAY + ["nfl_id"], how="semi").height)

print("\n== per-play player counts")
print(inp.group_by(PLAY).agg(pl.col("nfl_id").n_unique().alias("players")).select("players").describe())
print("roles per play:")
print(inp.select(PLAY + ["nfl_id", "player_role"]).unique().group_by(PLAY).agg(
    passers=(pl.col("player_role") == "Passer").sum(),
    targets=(pl.col("player_role") == "Targeted Receiver").sum(),
).group_by("passers", "targets").len().sort("len", descending=True))

print("\n== range checks")
print("x out [0,120]:", inp.filter(~pl.col("x").is_between(0, 120)).height, "/ output:", out.filter(~pl.col("x").is_between(0, 120)).height)
print("y out [0,53.3]:", inp.filter(~pl.col("y").is_between(0, 53.3)).height, "/ output:", out.filter(~pl.col("y").is_between(0, 53.3)).height)
print("ball_land_x out:", inp.select(PLAY + ["ball_land_x"]).unique().filter(~pl.col("ball_land_x").is_between(0, 120)).height)
print("ball_land_y out:", inp.select(PLAY + ["ball_land_y"]).unique().filter(~pl.col("ball_land_y").is_between(0, 53.3)).height)
print("o/dir out [0,360]:", inp.filter(~pl.col("o").is_between(0, 360) | ~pl.col("dir").is_between(0, 360)).height)
print("s>13:", inp.filter(pl.col("s") > 13).height, " a>15:", inp.filter(pl.col("a") > 15).height)

print("\n== supp categoricals")
for c in ["pass_result", "play_nullified_by_penalty", "team_coverage_man_zone", "team_coverage_type", "offense_formation",
          "dropback_type", "pass_location_type", "route_of_targeted_receiver", "receiver_alignment", "week"]:
    print(sup[c].value_counts().sort("count", descending=True))
