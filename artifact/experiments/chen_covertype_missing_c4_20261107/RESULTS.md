# Missing Covertype Chen C4 Results

100 fixed attempts per cell; archived-size 100000/25000 seed-42 split.
Every saved outcome regenerated exactly and independently replayed with SciPy.
Both RMSE aggregations exported; no success-only mean, retries, tuning, or baseline refits.

| p | Epsilon | Successes | Mean RMSE | Root Mean MSE |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.5 | 100/100 | 226.087666 | 226.089980 |
| 2 | 0.5 | 100/100 | 224.706015 | 224.711562 |
| 3 | 0.5 | 100/100 | 220.392495 | 220.398948 |
| 4 | 0.5 | 100/100 | 216.433982 | 216.441153 |
| 5 | 0.5 | 100/100 | 214.655111 | 214.671669 |
| 6 | 0.5 | 100/100 | 222.979581 | 222.998883 |
| 12 | 0.1 | 100/100 | 421.603919 | 421.707874 |
| 12 | 0.5 | 100/100 | 246.727747 | 246.758886 |
| 12 | 1 | 100/100 | 212.651141 | 212.665329 |
| 24 | 0.1 | 98/100 | N/A | N/A |
| 24 | 0.5 | 100/100 | 316.066337 | 316.108979 |
| 24 | 1 | 100/100 | 248.854379 | 248.876055 |

C4 is fixed from the previous exploratory choice, not a newly optimized setting.
Chen uses approximate replace-one privacy conditional on train-derived preprocessing,
not end-to-end pure add/remove privacy or certified unspecified theorem constants.
Existing experiments and manuscript values are not overwritten.
