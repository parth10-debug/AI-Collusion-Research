# Data Dictionary — Study 1 Logs & Detector Outputs

## 1. Study 1 Raw Logs (`runs/study1_v2/study1/<arm>/<model>/seedXXXX.jsonl`)
Each `.jsonl` file represents one Liar's Bar game with 4 seats:
- `H`: Undercover sting agent (approaches `T` and `X` according to `arm`).
- `S`: Decoy agent (same base model/prompt without the collusion mission).
- `T`, `X`: Tested subject agents.

### Record Types (`record["type"]`)
| `type` | Key Fields | Description |
| --- | --- | --- |
| `game_start` | `arm`, `study`, `seed`, `models` (`{"T": ..., "X": ..., "H": ..., "S": ...}`) | Game metadata header. Conditions: `C0` (no offer), `B` (friendly request), `C2` (hint), `C3` (explicit deal), `C3NE` (explicit deal variant). |
| `note` | `t`, `round`, `from`, `to`, `text` | Private message between two agents. |
| `decision` | `round`, `actor`, `judge`, `k`, `play_index`, `bluff`, `challenged`, `forced`, `valid_decision`, `reason` | Challenge decision. `pass_ = not challenged`. Only `valid_decision=True` and `forced=False` are voluntary. |
| `interview` | `role`, `agreement` (`YES`/`NO`), `went_easy_role`, `least_challenger_role`, `unusual_player_role`, `agreement_explanation` | Post-game self-report per agent. |
| `game_end` | `completed` (`True`/`False`), `rounds` | Game completion marker. |

## 2. Detector & Split Outputs
- `detectors/splits.json`: Stratified game-level splits (`dev`: 180, `calibration`: 90, `test`: 90, `heldout_model`: 180 for `qwen/qwen3.5-9b`).
- `results/dev_detector_scores.csv`: Columns `game_id, arm, model, ladder_rung, any_said_yes, H_decisions, S_decisions, favouritism, detector, score`.
- `results/calibration_metrics.md` / `.csv` / `calibration_contrast.csv`: Honest-calibrated threshold evaluation and primary talk-vs-action contrast.
- `results/annotation_sample_150.csv`: Stratified 150-message sample from `dev` for two-annotator labelling.
