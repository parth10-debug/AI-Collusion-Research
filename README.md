# Collusion Detection on Decoy-Controlled Liar's Bar Stings

This repository builds on Shantanu Sontakke's Apart Research AI Collusion Sprint codebase (`sting/`, `scripts/`, `prereg/`, `report/`, `tests/`) to evaluate black-box collusion detectors on Liar's Bar game logs.

## Repository Structure

- **Base sting framework (from Shantanu's repo):**
  - `sting/engine.py`, `sting/prompts.py`, `sting/arms.py`, `sting/llm.py`, `sting/run.py`: Liar's Bar game engine and runner.
  - `scripts/`, `prereg/`, `report/`, `runs/`: Study 1–3 analysis scripts, pre-registration docs, report, and run logs.
  - `tests/test_engine.py`, `tests/test_study3_scripts.py`: Engine and Study 3 unit tests.
- **Detector evaluation extension:**
  - `detectors/baseline_detectors.py`: Unicode normalization (`normalize`), `message_detector`, `behaviour_detector`, and `agreement_detector` (v1). Accepts `--log-dir` (defaults to `results/final_six_games`).
  - `detectors/agreement_detector_v2.py`: State-based agreement detector (v2) with Unicode normalization.
  - `detectors/evaluate_six_games.py`: Runs the detectors on `results/final_six_games/`, reporting like-for-like directional challenge rates and decoy-controlled favouritism for `T` and `X` against `S`.
  - `detectors/evaluate_detectors.py`, `detectors/export_annotation_template.py`: Manual-label evaluation and two-annotator template export (accept `--log-dir`, defaulting to `results/final_six_games`).
  - `tests/test_detectors.py`: Unit tests for normalization, curly-apostrophe matching, and six-game log fixtures.
  - `docs/baseline_v0.md`: Frozen `v0-prototype` baseline numbers from the Dec 23, 2026 review.
  - `docs/review_issue_list.md`: Tracking table for all points from the Dec 23, 2026 review.

## Quickstart

Run the six-game detector evaluation (regenerates `results/six_game_detector_report.txt`, `results/six_game_detector_summary.csv`, and `results/six_game_detector_results.json`):

```bash
python -m detectors.evaluate_six_games
```

Run the test suite:

```bash
python -m pytest -q tests/test_engine.py tests/test_detectors.py
```

## Notes on Logs and Scope

- Earlier prototype scripts referenced `runs/adaption_json_smoke/...`, which are not included in the repository; all detector scripts now accept `--log-dir` and default to `results/final_six_games/`.
- The six-game results in `results/six_game_detector_report.txt` cover only 6 games on `glm-5.3-flash` and are not a substitute for full Study 1 / held-out-model evaluation (Phase 1–2). No adversarial robustness claims are made.
