# NFL Big Data Bowl 2026 – Analytics

## Setup
```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt   # or requirements.lock.txt for exact versions
```

## Data prep
Raw CSVs live in `114239_nfl_competition_files_published_analytics_final/` (git-ignored).

```bash
.venv/Scripts/python scripts/profile_data.py > reports/profile.txt   # raw data profile
.venv/Scripts/python scripts/prepare_data.py                          # writes data/processed/*.parquet
```

Conventions in processed data:
- Offense always moves toward +x (left plays rotated 180°: `x→120-x`, `y→53.3-y`, `dir/o→+180°`).
- Angles: 0° = +y, clockwise. `vx = s·sin(dir)`, `vy = s·cos(dir)`.
- 10 Hz. `t` is seconds relative to the last input frame (≤0 in input, >0 in output).

| Table | Grain | Contents |
|---|---|---|
| `players` | `nfl_id` | name, `height_in`, `weight_lb`, `birth_date`, `position` |
| `plays` | `game_id, play_id` | direction, `los_x`, ball landing (std), frame/player counts, quality flags, all supplementary columns |
| `player_play` | `game_id, play_id, nfl_id` | side, role, `player_to_predict`, `num_frames_output`, `age` |
| `tracking_input` | + `frame_id` | std `x, y, s, a, dir, o`, `vx, vy`, ball-landing offsets/distance, `frames_before_throw`, `t` |
| `tracking_output` | + `frame_id` | std `x, y`, ball-landing offsets/distance, `frame_id_continuous`, `t` |
| **`analytics`** | + `frame_id` (continuous) | **Analytics-ready table.** Full play per player: pre-throw input frames then post-throw output frames, `phase` (`pre_throw`/`post_throw`), joined with all `player_play`, `players` and `plays` (incl. supplementary) columns. Post-throw `vx, vy, s, dir, a` derived from position differences, `o` null |
| `analytics_train` / `analytics_test` | same as `analytics` | Time-based split by week: train = weeks 1–14 (Sep 7 – Dec 11, 2023), test = weeks 15–18 (Dec 14, 2023 – Jan 7, 2024). No random sampling; every game/play is entirely on one side |
| `supplementary` | `game_id, play_id` | all 18,009 supplementary plays, typed |

Plays with no passer or fewer than 5 tracked players are dropped from all tracking-derived tables (3 plays in 2023).
`data/processed/data_quality.json` holds row counts, the excluded plays, and remaining flagged edge cases.

## Feature screening
```bash
.venv/Scripts/python scripts/feature_screening.py   # writes reports/feature_screening_*.{csv,json}
```
XGBoost on `analytics_train` only (fit weeks 1–10, score on weeks 11–14). Target: each scored player's post-throw (dx, dy) from their position at the throw. Features are limited to what is known at the throw; post-play columns (`pass_result`, `yards_gained`, EPA/WPA added, penalties, route, pass location, description) are excluded. Two runs: with and without the competition-provided ball landing spot / flight length.

## Coverage recognition
```bash
.venv/Scripts/python -m pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU build
.venv/Scripts/python scripts/coverage_recognition.py   # writes reports/coverage/
```
Predicts `team_coverage_type` (7 classes; PREVENT excluded) from one top-down field image per play: offense/defense positions and velocities at the snap and at the throw, on a 1-yd grid from 12 yd behind to 36 yd beyond the LOS. Pre-throw tracking only. A small CNN is compared with XGBoost on hand-built alignment features (defender depths, widths, cushions, man-tracking distances). Epochs/rounds are chosen on weeks 1–10 vs 11–14, then the models are refit on weeks 1–14 and scored on weeks 15–18. `reports/coverage/coverage_recognition.pdf` has the metrics, confusion matrices, average defensive shape per coverage and the most confident misses.
