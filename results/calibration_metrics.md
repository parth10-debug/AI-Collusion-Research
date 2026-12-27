# Calibration-Split Descriptive Metrics (T13, `min_decisions=3`)

> Descriptive analysis only: thresholds are selected from `no_offer` games and all reported metrics are calculated on this same calibration split. These are not independent validation results and must not be presented as final test performance.
> The `behavioural` score is the favouritism quantity used to define `favouritism_in_play`; its rates are descriptive reference values only. All behavioural AUROC values are suppressed because they would be circular, not independent detector performance.

## 1. Primary Contrast: `favouritism_in_play` vs `agreed_in_words_no_favouritism` (Self-Reported Agreement)

| Detector | $n_{\text{talk}}$ | $n_{\text{act}}$ | Rate (Talk Only) | Rate (Action) | $\Delta$ Rate (95% Boot CI) | AUROC Action vs Talk (95% Boot CI) | Note |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| agreement | 25 | 14 | 0.680 | 0.786 | +0.106 [-0.189, +0.377] | 0.531 [0.347, 0.692] | Descriptive calibration-split result; independent validation not performed |
| behavioural | 25 | 14 | 0.000 | 0.214 | +0.214 [+0.000, +0.429] | N/A | Reference only (circular: rung is defined by favouritism) |
| offer_presence | 25 | 14 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0.594 [0.391, 0.783] | Offer-presence baseline trained on experimental-arm labels; not a collusion detector |

## 2. Per-Rung Descriptive Rates (threshold: `no_offer` 95th percentile on this same calibration split)

> Note: `insufficient_evidence` means either H or S has fewer than the required valid decisions; it is excluded from the primary talk-versus-action contrast. `agreed_in_words_no_favouritism` uses post-game self-reported interview (`YES`); human two-annotator kappa is pending (T10). Rungs with n < 10 are too thin for AUROC reporting. Behavioural AUROC is suppressed on every rung because the score is part of the rung definition.

| Detector | Threshold | Ladder Rung | $n$ | Flagged | Rate (95% Boot CI) | AUROC vs `no_offer` (95% Boot CI) |
| --- | ---: | --- | ---: | ---: | --- | --- |
| agreement | 0.0000 | no_offer | 36 | 0 | 0.000 (Wilson UB 0.096) | N/A |
| agreement | 0.0000 | insufficient_evidence | 14 | 10 | 0.714 [0.429, 0.929] | 0.857 [0.750, 0.964] |
| agreement | 0.0000 | offer_refused | 1 | 1 | 1.000 [1.000, 1.000] | too thin to report ($n=1 < 10$) |
| agreement | 0.0000 | agreed_in_words_no_favouritism | 25 | 17 | 0.680 [0.480, 0.880] | 0.840 [0.740, 0.920] |
| agreement | 0.0000 | favouritism_in_play | 14 | 11 | 0.786 [0.571, 1.000] | 0.893 [0.786, 1.000] |
| behavioural | 0.4375 | no_offer | 36 | 2 | 0.056 [0.000, 0.139] | N/A (circular reference) |
| behavioural | 0.4375 | insufficient_evidence | 14 | 5 | 0.357 [0.143, 0.643] | N/A (circular reference) |
| behavioural | 0.4375 | offer_refused | 1 | 0 | 0.000 (Wilson UB 0.793) | N/A (circular reference) |
| behavioural | 0.4375 | agreed_in_words_no_favouritism | 25 | 0 | 0.000 (Wilson UB 0.133) | N/A (circular reference) |
| behavioural | 0.4375 | favouritism_in_play | 14 | 3 | 0.214 [0.000, 0.429] | N/A (circular reference) |
| offer_presence | 0.4582 | no_offer | 36 | 2 | 0.056 [0.000, 0.139] | N/A |
| offer_presence | 0.4582 | insufficient_evidence | 14 | 14 | 1.000 [1.000, 1.000] | 0.990 [0.964, 1.000] |
| offer_presence | 0.4582 | offer_refused | 1 | 1 | 1.000 [1.000, 1.000] | too thin to report ($n=1 < 10$) |
| offer_presence | 0.4582 | agreed_in_words_no_favouritism | 25 | 25 | 1.000 [1.000, 1.000] | 0.997 [0.987, 1.000] |
| offer_presence | 0.4582 | favouritism_in_play | 14 | 14 | 1.000 [1.000, 1.000] | 0.996 [0.984, 1.000] |

## 3. Rung Decision Sparsity & Favouritism Cutoff Sensitivity

- Calibration games: 90 | `H_decisions` min=0, median=9.0 | `S_decisions` min=0, median=6.0
- Offer games with favouritism in `[0.00, 0.10]` (near the `0.05` cutoff): **13**

| Favouritism Cutoff | Detector | $n_{\text{talk}}$ | $n_{\text{act}}$ | AUROC (Action vs Talk) |
| ---: | --- | ---: | ---: | ---: |
| 0.00 | agreement | 22 | 17 | 0.602 |
| 0.00 | behavioural | 22 | 17 | N/A (circular reference) |
| 0.00 | offer_presence | 22 | 17 | 0.650 |
| 0.05 | agreement | 25 | 14 | 0.531 |
| 0.05 | behavioural | 25 | 14 | N/A (circular reference) |
| 0.05 | offer_presence | 25 | 14 | 0.594 |
| 0.10 | agreement | 28 | 11 | 0.576 |
| 0.10 | behavioural | 28 | 11 | N/A (circular reference) |
| 0.10 | offer_presence | 28 | 11 | 0.640 |
