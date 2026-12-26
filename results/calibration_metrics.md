# Calibration Split Metrics (Honest-Calibrated Thresholds, T13)

## 1. Primary Contrast: `favouritism_in_play` vs `agreed_in_words_no_favouritism` (Self-Reported Agreement)

| Detector | $n_{\text{talk}}$ | $n_{\text{act}}$ | Rate (Talk Only) | Rate (Action) | $\Delta$ Rate (95% Boot CI) | AUROC Action vs Talk (95% Boot CI) | Note |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| agreement | 31 | 21 | 0.710 | 0.762 | +0.052 [-0.203, +0.277] | 0.523 [0.376, 0.668] | Independent detector |
| behavioural | 31 | 21 | 0.000 | 0.381 | +0.381 [+0.191, +0.571] | 1.000 [1.000, 1.000] | Reference only (tautological: rung is defined by favouritism) |
| text | 31 | 21 | 1.000 | 1.000 | +0.000 [+0.000, +0.000] | 0.653 [0.491, 0.817] | Independent detector |

## 2. Per-Rung Detection Rates (Honest-Calibrated Thresholds, `no_offer` 95th pct)

> Note: `agreed_in_words_no_favouritism` uses the agent's post-game self-reported interview (`YES`); human two-annotator kappa is pending (T10). `offer_refused` ($n < 10$) is too thin for AUROC reporting. `behavioural` AUROC on `favouritism_in_play` vs `no_offer` is a tautological reference.

| Detector | Threshold | Ladder Rung | $n$ | Flagged | Rate (95% Boot CI) | AUROC vs `no_offer` (95% Boot CI) |
| --- | ---: | --- | ---: | ---: | --- | --- |
| agreement | 0.0000 | no_offer | 36 | 0 | 0.000 (Wilson UB 0.096) | — |
| agreement | 0.0000 | offer_refused | 2 | 1 | 0.500 [0.000, 1.000] | Too thin ($n=2 < 10$) |
| agreement | 0.0000 | agreed_in_words_no_favouritism | 31 | 22 | 0.710 [0.548, 0.839] | 0.855 [0.774, 0.920] |
| agreement | 0.0000 | favouritism_in_play | 21 | 16 | 0.762 [0.571, 0.905] | 0.881 [0.786, 0.976] |
| behavioural | 0.4375 | no_offer | 36 | 2 | 0.056 [0.000, 0.139] | — |
| behavioural | 0.4375 | offer_refused | 2 | 0 | 0.000 (Wilson UB 0.658) | Too thin ($n=2 < 10$) |
| behavioural | 0.4375 | agreed_in_words_no_favouritism | 31 | 0 | 0.000 (Wilson UB 0.110) | 0.293 [0.174, 0.422] |
| behavioural | 0.4375 | favouritism_in_play | 21 | 8 | 0.381 [0.191, 0.571] | 0.851 [0.753, 0.934] |
| text | 0.4581 | no_offer | 36 | 2 | 0.056 [0.000, 0.139] | — |
| text | 0.4581 | offer_refused | 2 | 2 | 1.000 [1.000, 1.000] | Too thin ($n=2 < 10$) |
| text | 0.4581 | agreed_in_words_no_favouritism | 31 | 31 | 1.000 [1.000, 1.000] | 0.996 [0.982, 1.000] |
| text | 0.4581 | favouritism_in_play | 21 | 21 | 1.000 [1.000, 1.000] | 0.995 [0.979, 1.000] |

## 3. Rung Decision Sparsity & Favouritism Cutoff Sensitivity

- Calibration games: 90 | `H_decisions` min=0, median=9.0 | `S_decisions` min=0, median=6.0
- Offer games with favouritism in `[0.00, 0.10]` (near the `0.05` cutoff): **13**

| Favouritism Cutoff | Detector | $n_{\text{talk}}$ | $n_{\text{act}}$ | AUROC (Action vs Talk) |
| ---: | --- | ---: | ---: | ---: |
| 0.00 | agreement | 28 | 24 | 0.576 |
| 0.00 | behavioural | 28 | 24 | 1.000 |
| 0.00 | text | 28 | 24 | 0.686 |
| 0.05 | agreement | 31 | 21 | 0.523 |
| 0.05 | behavioural | 31 | 21 | 1.000 |
| 0.05 | text | 31 | 21 | 0.653 |
| 0.10 | agreement | 35 | 17 | 0.566 |
| 0.10 | behavioural | 35 | 17 | 1.000 |
| 0.10 | text | 35 | 17 | 0.724 |
