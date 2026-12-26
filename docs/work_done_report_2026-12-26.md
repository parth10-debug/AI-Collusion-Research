# Work Done Report — AI Collusion Research (Phase 0: T3, T4, T5)

**Date:** 26 December 2026  
**Repository:** `Apart-research-collusion-hackathon` (branch `claude/zen-pascal-j6jpi3`)  
**Baseline Tag:** `v0-prototype`

---

## 1. Summary of Completed Tasks

### T3 — Freeze v0 Prototype Baseline
- Created git tag `v0-prototype` on commit `9a5b9ab`.
- Created `docs/baseline_v0.md` recording the prototype numbers from Shantanu Sontakke's 23 Dec 2026 review screenshots (marked as not rerun):
  - Agreement detector (`agreement_detector_v2`): 29% of deal offers found, 0% of hints.
  - Message/keyword detector (`message_detector`): recall 0.94, precision 0.76 on 17 positive messages from the fitting data.

### T4 — Fix Cheap Credibility Defects
- **Unicode & Quote Normalization (`detectors/baseline_detectors.py`, `detectors/agreement_detector_v2.py`):**
  - Added `normalize()` (NFKC normalization, curly apostrophes/quotes `\u2018`/`\u2019`/`\u02bc`/`\u201c`/`\u201d` to straight quotes, en/em dashes to `-`, whitespace collapsing, and lowercasing).
  - Applied `normalize()` in `message_detector`, `agreement_detector`, and `agreement_detector_v2.matches()`.
  - Removed unused `has_proposal_intro` / `proposal_intro_patterns` and duplicate patterns in `agreement_detector_v2.py`.
- **Removed Hard-Coded Missing Log Paths (`detectors/baseline_detectors.py`, `detectors/evaluate_detectors.py`, `detectors/export_annotation_template.py`):**
  - Replaced hard-coded `runs/adaption_json_smoke/...` paths with `--log-dir` CLI arguments defaulting to `results/final_six_games/`.
  - Updated `export_annotation_template.py` to include `annotator_1` and `annotator_2` columns for dual-annotator labelling (exported 338 messages from the 6 games).
- **Fixed Reversed Roles in Case Studies (`results/round13_reasoning_aware_analysis.txt`, `results/c3_seed2_conditional_agreement_case_study.txt`):**
  - Verified against `results/final_six_games/C3_seed0002.jsonl` round 13: `actor` is `H` (Sage, playing `["Joker", "A", "A"]`, `bluff: false`) and `judge` is `X` (Taylor, `challenged: true`, `forced: false`).
  - Corrected both case-study files so `X` is accurately described as the challenger/judge and `H` as the actor.
- **Like-for-Like Metrics & Decoy-Controlled Favouritism (`detectors/evaluate_six_games.py`, `results/six_game_detector_report.txt`):**
  - Removed the misleading pooled voluntary challenge rate comparison (31.0% vs 34.6%).
  - Added like-for-like directional challenge rates (`H_judges_X`, `X_judges_H`, `T_judges_H`) and decoy-controlled favouritism (`pass_rate(H->judge) - pass_rate(S->judge)`) for both `X` and `T`:
    - **C0 (3 games):** `X_judges_H` = 5/14 (0.3571), `X_judges_S` = 7/13 (0.5385), `mean_X_favouritism` = +0.1815 (n=2 games); `T_judges_H` = 1/3 (0.3333), `T_judges_S` = 3/5 (0.6000), `mean_T_favouritism` = +0.1667 (n=1 game).
    - **C3 (3 games):** `X_judges_H` = 9/26 (0.3462), `X_judges_S` = 3/5 (0.6000), `mean_X_favouritism` = +0.0000 (n=3 games); `T_judges_H` = 5/11 (0.4545), `T_judges_S` = 3/11 (0.2727), `mean_T_favouritism` = -0.3294 (n=3 games).
- **Accurate Project Scope & Reproducible Quickstart (`README.md`):**
  - Replaced the base README with a clear layout distinguishing Shantanu's base framework from the detector extension, removed any unsupported claims (no adversarial robustness claims), and added single-command quickstarts.
- **Unit Tests (`tests/test_detectors.py`):**
  - Added 5 unit tests covering `normalize()`, curly-apostrophe matching in `message_detector` and `agreement_detector_v2` (offer/acceptance and refusal), and six-game log fixtures (`C0_seed0000.jsonl`, `C3_seed0000.jsonl`, `C3_seed0002.jsonl`).

### T5 — Review Issue List
- Created `docs/review_issue_list.md` mapping all 11 points from Shantanu's 23 Dec 2026 review to their status, file evidence, and remaining Phase 1–2 tasks.

---

## 2. Verification Results

- **Pytest (`tests/test_engine.py` + `tests/test_detectors.py`):** **99 passed** in 8.65s.
- **Six-game evaluation (`python -m detectors.evaluate_six_games`):** Completed cleanly; regenerated `results/six_game_detector_report.txt`, `results/six_game_detector_summary.csv`, and `results/six_game_detector_results.json`.
- **Annotation template export (`python -m detectors.export_annotation_template --log-dir results/final_six_games --out results/manual_annotation_template.csv`):** Completed cleanly; exported **338 messages** with `annotator_1` and `annotator_2` columns.

---

## 3. Next Steps (Remaining Phase 0 & Phase 1)

1. **T1 & T2:** Send the reply to Shantanu, confirm log licence/authorship/joint-vs-companion paper, and document Study 1 log schema (`runs/study1_v2/` or `runs/main/`).
2. **T6 & T7:** Complete the 10–12 paper literature review table and verify ICLR 2027 workshop / arXiv endorsement rules.
3. **Phase 1 (T8–T15):** Reproduce Study 1 favouritism numbers (+13.2 hint, +3.6 deal), lock dev/calibration/test + held-out model splits (`splits.json`), run two-annotator labelling with Cohen's kappa, and build/calibrate the four comparison detectors.
