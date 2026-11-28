# Four Missing Correlated Chen C4 Settings

Mean per-fit RMSE, not sqrt(mean test MSE). Existing baselines are not refit.
Exactly 100 fixed attempts per setting; no retries or success-only mean.

| p | epsilon | mean RMSE | successes |
| ---: | ---: | ---: | ---: |
| 4 | 1 | 0.041292 | 100/100 |
| 4 | 10 | 0.030990 | 100/100 |
| 5 | 1 | 0.038281 | 100/100 |
| 5 | 10 | 0.030533 | 100/100 |

C4 is exploratory and unranked. Empirical normalization is not end-to-end private.
The epsilon10 Gaussian calibration extends beyond the stated alpha<=1 analysis.
See [DESIGN.md](DESIGN.md), [summary.csv](summary.csv), [audit.json](audit.json).
