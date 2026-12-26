# Review Issue List (Shantanu Sontakke Review, 23 Dec 2026)

| # | Review Point | Status | Evidence / Target | Notes |
| --- | --- | --- | --- | --- |
| 1 | Too few runs (6 games on 1 model, no intervals or sample-size reasoning) | Agreed — Scheduled (Phase 1–2) | T8, T9, T15, T17 | Will evaluate on Study 1 logs (540 games) + additional API games with cluster-bootstrap CIs. |
| 2 | Fitted detectors (rules copied from and scored on the same 6 games) | Agreed — Frozen v0, Fix in Phase 1 | `v0-prototype` tag, `docs/baseline_v0.md`, T9, T11 | v0 frozen; Phase 1 will tune only on dev split and lock test split. |
| 3 | Curly apostrophes, polite refusals, and withdrawals break patterns | Partially Fixed (T4) / Remainder in T11 | `detectors/baseline_detectors.py`, `detectors/agreement_detector_v2.py`, `tests/test_detectors.py` | Unicode/curly-quote normalization and unit tests added in T4; broader phrasing/hints/withdrawals in T11. |
| 4 | Decoy `S` and second tested agent `T` unused | Fixed in six-game eval (T4) / Full Study 1 in T8 | `detectors/evaluate_six_games.py`, `results/six_game_detector_report.txt` | Added `T_judges_H`, `X_judges_S`, `T_judges_S`, and decoy-controlled favouritism per agent. |
| 5 | Pooled challenge-rate comparison (31% vs 35%) mixes decision sets | Fixed (T4) | `detectors/evaluate_six_games.py`, `results/six_game_detector_report.txt` | Removed pooled rate comparison; reports like-for-like counts (`X_judges_H`: 5/14 in C0 vs 9/26 in C3). |
| 6 | Behaviour detector decides nothing | Agreed — Scheduled (T12, T13) | T12, T13 | Will wrap decoy-controlled favouritism as a scored detector with honest-calibrated threshold. |
| 7 | One labeller, no Cohen's kappa, no benign-cooperation arm | Agreed — Scheduled (T10) | `detectors/export_annotation_template.py`, T10 | Export template updated with `annotator_1` and `annotator_2`; kappa check scheduled in T10. |
| 8 | Claims ahead of work ("adversarial robustness" in title) | Fixed (T4) | `README.md` | Renamed project description to match what is tested; removed adversarial robustness claims. |
| 9 | Literature review planned last | Agreed — Scheduled (T6) | T6 | Moving literature review to Phase 0 before new experiments. |
| 10 | Round-13 case study has roles reversed | Fixed (T4) | `results/round13_reasoning_aware_analysis.txt`, `results/c3_seed2_conditional_agreement_case_study.txt` | Verified against `results/final_six_games/C3_seed0002.jsonl` round 13 (`actor: H`, `judge: X`); corrected both files. |
| 11 | Evaluation scripts fail on missing hard-coded logs (`runs/adaption_json_smoke/...`) | Fixed (T4) | `detectors/baseline_detectors.py`, `detectors/evaluate_detectors.py`, `detectors/export_annotation_template.py` | Replaced hard-coded paths with `--log-dir` CLI option defaulting to `results/final_six_games`. |
