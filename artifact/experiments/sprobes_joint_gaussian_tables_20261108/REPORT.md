# Joint Gaussian SS vs S-PROBES and naive Laplace

10000 newly fitted and replay-verified outcomes; 100 fixed noise repeats per arm/setting.
Same datasets, preprocessing, held-out tests, and noise-SD spectral ridge convention.
Each dataset is fixed across repeats; repeats measure DP-noise variation, not fresh-dataset variation.
Gaussian: one joint vector release, analytic calibration, delta=1/n_total^2.
Laplace and S-PROBES: pure epsilon-DP conditional on fixed preprocessing.
The Gaussian privacy guarantee is approximate, not the same pure-DP requirement.

These are NEW matched runs, not replacements for historical manuscript values.
The existing manuscript and previous experiments were not edited.

## Table 1: Covertype (100000 train / 25000 test)

| p | OLS | Laplace eps=1 | S-PROBES eps=1 | Joint Gaussian eps=1 | Laplace eps=10 | S-PROBES eps=10 | Joint Gaussian eps=10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 220.41512 | 220.41589 | NA | 220.41922 | 220.41510 | NA | 220.41511 |
| 2 | 216.29336 | 216.30184 | NA | 216.31157 | 216.29336 | NA | 216.29346 |
| 3 | 209.11139 | 209.15117 | NA | 209.15451 | 209.11182 | NA | 209.11152 |
| 4 | 198.62185 | 198.74111 | NA | 198.73113 | 198.62253 | NA | 198.62264 |
| 5 | 187.71020 | 187.96211 | NA | 187.90425 | 187.71142 | NA | 187.71248 |
| 6 | 187.49562 | 188.26981 | 187.58738 | 187.90558 | 187.50277 | 187.49629 | 187.50035 |
| 8 | 182.75306 | 185.80694 | 183.16982 | 183.82144 | 182.78855 | 182.75733 | 182.76665 |
| 12 | 171.57500 | 230.85660 | 177.15890 | 178.18228 | 171.98893 | 171.63061 | 171.67040 |
| 15 | 161.07390 | 277.53911 | 172.62360 | 177.91561 | 162.34510 | 161.18489 | 161.27880 |
| 20 | 149.67949 | 292.04821 | 202.83086 | 204.80745 | 154.95996 | 150.00933 | 150.16406 |
| 24 | 141.17972 | 361.40978 | 239.69847 | 213.55475 | 160.08165 | 141.97923 | 141.95103 |

## Table 2: Correlated synthetic (total n=10000p; 80/20 split)

| p | OLS | Laplace eps=1 | S-PROBES eps=1 | Joint Gaussian eps=1 | Laplace eps=10 | S-PROBES eps=10 | Joint Gaussian eps=10 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.03025 | 0.03109 | NA | 0.03092 | 0.03025 | NA | 0.03026 |
| 5 | 0.02990 | 0.03184 | NA | 0.03125 | 0.02992 | NA | 0.02992 |
| 6 | 0.02998 | 0.03318 | 0.03041 | 0.03183 | 0.03001 | 0.02998 | 0.03000 |
| 8 | 0.03027 | 0.03391 | 0.03132 | 0.03268 | 0.03040 | 0.03028 | 0.03033 |
| 12 | 0.03030 | 0.03575 | 0.03130 | 0.03225 | 0.03051 | 0.03035 | 0.03044 |
| 15 | 0.03004 | 0.03804 | 0.03118 | 0.03243 | 0.03042 | 0.03010 | 0.03019 |
| 20 | 0.03011 | 0.03939 | 0.03194 | 0.03276 | 0.03053 | 0.03014 | 0.03022 |
| 24 | 0.03003 | 0.04254 | 0.03302 | 0.03299 | 0.03105 | 0.03020 | 0.03027 |

## Calibration and interpretation

K=(p+1)(p+4)/2 includes the unique upper-triangular Gram and cross vector.
Add/remove sensitivity is K in L1 and sqrt(K) in L2 for public unit-bounded rows.
Naive Laplace per-coordinate sum variance: 2K^2/epsilon^2.
Gaussian per-coordinate sum variance: sigma^2 from the analytic Gaussian privacy equation.
At epsilon=1, the looser classical sufficient bound is 2K ln(1.25/delta).
The classical epsilon<=1 formula is NOT applied at epsilon=10.
Variances are unnormalized SS sums, not prediction variance or total vector variance.
For means divide by the squared public reference sample size; that is not a private-count ratio guarantee.
Both SS coordinates and S-PROBES cells are released together, not separately reported output events.
Train-only min/max bounds and Covertype feature selection are data-dependent and NOT DP accounted.
Therefore these are conditional mechanism comparisons, not end-to-end private pipelines.
Noise seeds/coefficients and raw data fingerprints are research artifacts, not a DP release.
NA: no source S-PROBES design for p<6. No dummy features or invented designs.

[All means, SDs, sample counts and variances](output/summary.csv).
[Frozen settings and source hashes](output/protocol.json).
