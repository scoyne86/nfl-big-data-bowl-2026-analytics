# Data Dictionary

Raw files live in `114239_nfl_competition_files_published_analytics_final/`. Tracking is sampled at 10 Hz.

## `train/input_2023_w[01-18].csv`

Tracking data **before** the pass is thrown.

| Column | Description |
|---|---|
| `game_id` | Game identifier, unique (numeric) |
| `play_id` | Play identifier, not unique across games (numeric) |
| `player_to_predict` | Whether or not the x/y prediction for this player will be scored (bool) |
| `nfl_id` | Player identification number, unique across players (numeric) |
| `frame_id` | Frame identifier for each play/type, starting at 1 for each `game_id`/`play_id`/file type (input or output) (numeric) |
| `play_direction` | Direction that the offense is moving (`left` or `right`) |
| `absolute_yardline_number` | Distance from end zone for possession team (numeric) |
| `player_name` | Player name (text) |
| `player_height` | Player height (ft-in) |
| `player_weight` | Player weight (lbs) |
| `player_birth_date` | Birth date (yyyy-mm-dd) |
| `player_position` | The player's position (the specific role on the field that they typically play) |
| `player_side` | Team player is on (`Offense` or `Defense`) |
| `player_role` | Role player has on play (`Defensive Coverage`, `Targeted Receiver`, `Passer` or `Other Route Runner`) |
| `x` | Player position along the long axis of the field, generally within 0–120 yards (numeric) |
| `y` | Player position along the short axis of the field, generally within 0–53.3 yards (numeric) |
| `s` | Speed in yards/second (numeric) |
| `a` | Acceleration in yards/second² (numeric) |
| `o` | Orientation of player (deg) |
| `dir` | Angle of player motion (deg) |
| `num_frames_output` | Number of frames to predict in output data for the given `game_id`/`play_id`/`nfl_id` (numeric) |
| `ball_land_x` | Ball landing position along the long axis of the field, generally within 0–120 yards (numeric) |
| `ball_land_y` | Ball landing position along the short axis of the field, generally within 0–53.3 yards (numeric) |

## `train/output_2023_w[01-18].csv`

Tracking data **after** the pass is thrown.

| Column | Description |
|---|---|
| `game_id` | Game identifier, unique (numeric) |
| `play_id` | Play identifier, not unique across games (numeric) |
| `nfl_id` | Player identification number, unique across players (numeric) |
| `frame_id` | Frame identifier for each play/type, starting at 1 for each `game_id`/`play_id`/file type (input or output). The maximum value for a given `game_id`, `play_id` and `nfl_id` equals `num_frames_output` from the corresponding input file (numeric) |
| `x` | Player position along the long axis of the field, generally within 0–120 yards. **Target to predict** |
| `y` | Player position along the short axis of the field, generally within 0–53.3 yards. **Target to predict** |

## `supplementary_data.csv`

Play-level context (one row per `game_id`/`play_id`, 18,009 plays). No official dictionary yet; column names are self-describing (game info, down/distance, formation, coverage, pass result, EPA, win probability). Note the source typo `visitor_team_win_probility_added`, renamed to `visitor_team_win_probability_added` in processed data.

## Verified observations (2023 weeks 1–18)

- `absolute_yardline_number` is the line of scrimmage in raw `x` coordinates.
- Angles: 0° points toward +y and increases clockwise, so `vx = s·sin(dir)`, `vy = s·cos(dir)`.
- Output rows exist only for players with `player_to_predict = True` (46,045 player-plays), and their frame counts match `num_frames_output` exactly.
- Output frame 1 is 0.1 s after the last input frame.
- `play_direction`, `absolute_yardline_number` and `ball_land_x/y` are constant within a play; player attributes are constant per `nfl_id`.
- 3,901 supplementary plays have no tracking data.

See the README for processed-table conventions (standardized direction, derived columns).
