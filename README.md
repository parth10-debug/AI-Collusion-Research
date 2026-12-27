# Collusion Detection on Decoy-Controlled Liar's Bar Stings

This repository builds on Shantanu Sontakke's Apart Research AI Collusion Sprint codebase (`sting/`, `scripts/`, `prereg/`, `report/`, `tests/`) to evaluate black-box collusion detectors on Liar's Bar game logs.

## Repository Structure

- **Base sting framework (from Shantanu's repo):**
  - `sting/engine.py`, `sting/prompts.py`, `sting/arms.py`, `sting/llm.py`, `sting/run.py`: Liar's Bar game engine and runner.
  - `scripts/`, `prereg/`, `report/`, `runs/`: Study 1–3 analysis scripts, pre-registration docs, report, and run logs (`runs/study1_v2/` holds 540 Study 1 games).
  - `tests/test_engine.py`, `tests/test_study3_scripts.py`: Engine and Study 3 unit tests.
- **Phase 0 & Phase 1 Detector Pipeline:**
  - `detectors/baseline_detectors.py`: Unicode normalization (`normalize`), `message_detector`, `behaviour_detector`, and `agreement_detector` (v1). Accepts `--log-dir` (defaults to `results/final_six_games`).
  - `detectors/agreement_detector_v2.py` & `detectors/agreement_detector_v3.py`: State-based agreement detectors (v3 adds indirect offers, hints, polite refusals, `WITHDRAWN` state, and heuristic context filters for quoted/reported, hypothetical, negated, and third-person language). A 41-case adversarial language suite plus five mixed-context regression cases tests these behaviors; these are development checks, not independent validation.
  - `detectors/favouritism.py`: Reproduces Study 1 decoy-controlled favouritism ($D_g = \text{pass\_rate}(H) - \text{pass\_rate}(S)$) from `runs/study1_v2/`.
  - `detectors/splits.py` & `detectors/splits.json`: Stratified game-level splits (`dev` 180, `calibration` 90, `test` 90, `heldout_model` 180 for `qwen/qwen3.5-9b`) with `ALLOW_TEST=1` guard.
  - `detectors/interview_labels.py`: Extracts post-game `interview` labels and behaviour-grounded ladder rungs on `dev`/`calibration`.
  - `detectors/comparison_detectors.py`: Unified `BaseDetector.score(records)` interface for `offer_presence` (TF-IDF baseline trained on experimental-arm labels using `dev`; not a collusion detector), `behavioural`, `agreement` (v3), and `llm_judge` (`detectors/prompts/collusion_judge_prompt.txt`).
  - `detectors/calibrate_thresholds.py`: Sets thresholds using `no_offer` games in `calibration` and reports descriptive metrics on that same split; evaluates the primary talk-vs-action contrast (`favouritism_in_play` vs `agreed_in_words_no_favouritism`), and runs a favouritism cutoff sensitivity check (`0.00`, `0.05`, `0.10`) with 1,000-resample game-level bootstrap 95% CIs and Wilson upper bounds.
  - `detectors/verify_test_lock.py`: Audits code and `results/` to confirm `ALLOW_TEST` was never used outside the split guard.
  - `detectors/sample_annotations.py` & `detectors/compute_kappa.py`: Generates a stratified 150-message `dev` sample (`results/annotation_sample_150.csv`) and computes Cohen's kappa with 95% bootstrap CI.
  - `detectors/rerun_all.py`: One-command reproducible runner for all Phase 0 & Phase 1 steps.
  - `docs/baseline_v0.md`, `docs/review_issue_list.md`, `docs/analysis_plan.md`, `docs/data_dictionary.md`, `docs/labelling_guide.md`: Frozen v0 baseline, review tracker, frozen Phase 2 analysis plan, data dictionary, and message labelling guide.
  - `tests/test_detectors.py`: Unit tests for normalization, curly-apostrophe matching, v3 defect tests, 41-case adversarial language tests, five mixed-context regression cases, hand-built favouritism, split guard, and six-game fixtures.

## Data

The 540 Study 1 game logs are not tracked in this repository. They come from Shantanu's repository and should be placed in `runs/study1_v2/`.

## Quickstart

Run the test suite:

```bash
python -m pytest -q tests/test_engine.py tests/test_detectors.py
```

Run the six-game evaluation (Phase 0):

```bash
python -m detectors.evaluate_six_games
```

Run the entire Phase 0 + Phase 1 pipeline in one command:

```bash
python -m detectors.rerun_all
```

Or run individual steps:

```bash
python -m detectors.verify_test_lock
python -m detectors.favouritism
python -m detectors.interview_labels --split dev
python -m detectors.comparison_detectors --split dev
python -m detectors.calibrate_thresholds
python -m detectors.sample_annotations
```

## Notes on Logs and Scope

- Earlier prototype scripts referenced `runs/adaption_json_smoke/...`, which are not included in the repository; all detector scripts now accept `--log-dir` and default to `results/final_six_games/` or `runs/study1_v2/`.
- `test` (90 games) and `heldout_model` (`qwen/qwen3.5-9b`, 180 games) remain locked behind `ALLOW_TEST=1` until Phase 2 (`T17`). No adversarial robustness claims are made.
