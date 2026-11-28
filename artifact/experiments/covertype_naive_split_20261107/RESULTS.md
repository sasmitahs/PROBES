# Covertype Naive Equal-Budget Split Results

Completed 16 cells, 100 fixed attempts per cell, archived 100000/25000 population.
Existing revision Split-Laplace spectral-regularized solver, not the unregularized extension variant.
Unclipped RMSE in original elevation units. Both aggregates are conditional on success;
failed draws remain counted and are never replaced. Zero successes yields null.

| p | epsilon | Successes/attempts | Mean RMSE | sqrt(mean MSE) | Table value |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | 100/100 | 220.416218941 | 220.416218947 | 220.416218941 |
| 1 | 10 | 100/100 | 220.415101796 | 220.415101796 | 220.415101796 |
| 2 | 1 | 100/100 | 216.303039947 | 216.303040748 | 216.303039947 |
| 2 | 10 | 100/100 | 216.293232683 | 216.293232686 | 216.293232683 |
| 3 | 1 | 100/100 | 209.141953950 | 209.141956973 | 209.141953950 |
| 3 | 10 | 100/100 | 209.111189473 | 209.111189479 | 209.111189473 |
| 4 | 1 | 100/100 | 198.739616268 | 198.739650941 | 198.739616268 |
| 4 | 10 | 100/100 | 198.622417992 | 198.622418013 | 198.622417992 |
| 5 | 1 | 100/100 | 187.978141037 | 187.978312760 | 187.978141037 |
| 5 | 10 | 100/100 | 187.713736468 | 187.713736584 | 187.713736468 |
| 6 | 1 | 100/100 | 188.213237100 | 188.213990447 | 188.213237100 |
| 6 | 10 | 100/100 | 187.502035186 | 187.502035379 | 187.502035186 |
| 12 | 1 | 100/100 | 213.922687445 | 217.061216120 | 217.061216120 |
| 12 | 10 | 100/100 | 171.945863091 | 171.946023983 | 171.946023983 |
| 24 | 1 | 100/100 | 349.747023092 | 368.692893768 | 368.692893768 |
| 24 | 10 | 100/100 | 163.900230759 | 166.708712183 | 166.708712183 |

Table value uses mean per-fit RMSE for p<=6, sqrt(mean MSE) for p=12,24.
All sufficient statistics independently rebuilt with einsum; saved noise regenerated exactly;
all solves replayed with SciPy eigendecomposition/positive-definite solve and BLAS predictions.
Maximum coefficient difference: 4.01900734914e-13; prediction difference: 5.41604094906e-10.
Protected manuscript/ledger/protocol hashes unchanged: False.
Training-based preprocessing is not privatized. Raw statistics, fixed seeds and predictions are
research witnesses, not a jointly differentially private release. No new data downloads.
No inference across datasets or new hyperparameter selection is claimed.
