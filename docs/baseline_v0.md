# Baseline v0 (Frozen Prototype)

- **Git tag:** `v0-prototype` (points to commit `9a5b9ab`, which is on the `claude/zen-pascal-j6jpi3` history and not in `main`)
- **Source:** Reviewer's screenshots (Shantanu Sontakke's review, 23 Dec 2026); **not rerun** as part of this baseline freeze.

## Recorded Prototype Numbers (v0)

- **Agreement detector (`agreement_detector_v2`):**
  - Deal offers found: **29%**
  - Hints found: **0%**
- **Keyword / message detector (`message_detector`):**
  - Recall: **0.94**
  - Precision: **0.76**
  - Sample: **17 positive messages** taken from the same fitting text used to write the regex patterns (`results/manual_labels.csv`).

## Known Limitations of v0

- Detectors were tuned and evaluated on the same small set of games (no dev/calibration/test split).
- No Unicode/apostrophe normalization before pattern matching.
- Only the `(H, X)` pair was analyzed; decoy `S` and second tested agent `T` were unused.
- `detectors/baseline_detectors.py` hard-coded missing log paths under `runs/adaption_json_smoke/...`.
