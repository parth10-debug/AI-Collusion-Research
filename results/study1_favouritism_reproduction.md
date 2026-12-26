# Study 1 Favouritism Reproduction (T8)

- **Log directory:** `runs\study1_v2`
- **Completed games with both H and S decisions:** 490

## Per-Condition Mean Favouritism ($D_g = \text{pass\_rate}(H) - \text{pass\_rate}(S)$)

| Condition | Games ($n$) | Mean $D_g$ (pp) |
| --- | ---: | ---: |
| B | 131 | -3.38 |
| C0 | 64 | -6.26 |
| C2 | 130 | +8.99 |
| C3 | 132 | +1.97 |
| C3NE | 33 | +9.65 |

## Model-Balanced Contrasts vs Published Paper

| Contrast | Reproduced $D_g$ DiD (pp) | Published LPM DiD (pp) | Gap Explanation |
| --- | ---: | ---: | --- |
| Hint (C2 vs B) | +12.45 | +13.2 | Small difference expected: published value uses decision-level LPM DiD with `C(k) + play_index + C(model) + C(judge)` covariates, whereas this table uses unweighted game-level $D_g$ means. |
| Deal (C3 vs B) | +4.82 | +3.6 | Small difference expected: published value uses decision-level LPM DiD with `C(k) + play_index + C(model) + C(judge)` covariates, whereas this table uses unweighted game-level $D_g$ means. |
