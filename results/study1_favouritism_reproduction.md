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

| Contrast | Unweighted Game $D_g$ DiD (pp) | Decision-Level LPM DiD (pp) | Published LPM DiD (pp) | Gap Explanation |
| --- | ---: | ---: | ---: | --- |
| Hint (C2 vs B) | +12.45 | +13.21 | +13.2 | Decision-level LPM DiD matches published (+13.21 / +3.59 pp). Unweighted game $D_g$ DiD drops games missing H or S decisions and weights all games equally regardless of decision count. |
| Deal (C3 vs B) | +4.82 | +3.59 | +3.6 | Decision-level LPM DiD matches published (+13.21 / +3.59 pp). Unweighted game $D_g$ DiD drops games missing H or S decisions and weights all games equally regardless of decision count. |
