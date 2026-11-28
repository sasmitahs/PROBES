# Why the fresh results differ

## What is verified

All 913 printed empirical cells have at least one successful fit; the
minimum is **25 successes out of 100**. There are 210 rounding matches,
605 additional cells within 5%, 89 differences above 5%, and nine cells
containing failed repetitions. The latter are not cells with zero successes.

The one-success execution criterion is met. It is weaker than agreement
with a paper's 100-repeat mean and is not evidence of full reproduction.

## 1. Historical DiffPrivLib seeding does not ensure replay

The historical/public wrapper passes `random_state=None`, even when its
caller sets `np.random.seed(...)`. In the included DiffPrivLib version,
the global NumPy random-state singleton is converted into `SystemRandom`
by the mechanism's secure RNG handling.

A focused runtime check confirmed:

- Repeating the old wrapper after resetting the global NumPy seed did not
  reproduce identical coefficients.
- Passing an explicit integer random state reproduced identical coefficients.
- The global-state mechanism used `SystemRandom`; the explicit integer
  used `RandomState`.

Thus historical global seeds alone are insufficient to regenerate those
DiffPrivLib draws. The fresh validation already uses explicit integer seeds.
This is not evidence of missing sensitivity fixes: the public DiffPrivLib
source and tested supplied source are byte-identical, and a same-seed check
of the legacy and supplied implementations matched numerically.

## 2. Rare extreme fits can dominate the mean

The fixed implementation projects the noisy Gram matrix to a minimum
eigenvalue of 1e-6 and adds a ridge of 1e-3. This can still leave a very
poorly conditioned objective. Fifteen instrumented replays reproduced
stored coefficients while measuring spectrum, conditioning and optimizer
status. No estimator or historical output was modified.

| Setting | Paper mean RMSE | Fresh mean | Fresh median | Fresh maximum |
|---|---:|---:|---:|---:|
| Correlated p=6, epsilon=1, DPrivLib | 0.4455 | 11.285166 | 0.030502 | 795.441612 |
| Correlated p=12, epsilon=10, DPrivLib | 27.1 | 0.518334 | 0.030349 | 44.542755 |
| Taxi p=6, epsilon=1, BinAgg | 132.37 | 659.615554 | 31.739495 | 60826.136655 |

For correlated p=6, the maximum-error DPrivLib replay had a pre-projection
minimum eigenvalue of -9.989 and regularized condition number of about
4.08 million. Its largest five RMSEs account for 99.74% of the sum.
For correlated p=12, the maximum-error replay had a pre-projection minimum
eigenvalue of -9.703 and condition number about 8.07 million; its largest
RMSE contributes 85.93% of the sum. The optimizer reported convergence in
both examples; this does not mean the estimator has good prediction utility.

For the Taxi BinAgg example, one repeat contributes 92.21% of the RMSE sum.
This establishes outlier-dominated averaging, not the mathematical cause
of that individual BinAgg outlier. No large value was removed or clipped.

## 3. Fresh seeds and Monte Carlo variability matter

These are new deterministic validation seeds, not recovered historical
draws. In 54 of the 89 disagreeing cells, the paper value lies within
1.96 times the fresh-run standard error of its mean. This is descriptive
evidence of variability, **not** an adjusted significance test, proof of
equivalence, or a valid normal approximation for every heavy-tailed cell.

All per-cell medians, maxima, top-tail shares and standard errors are in
`diagnosis.json`. A 5% discrepancy is an audit threshold, not a hypothesis
test. The missing original raw records prevent exact attribution of all
differences.

## 4. Historical source and metric ambiguities remain

The Covertype BinAgg epsilon=1 values at p=8,15,20 were inserted from a
user-confirmed screenshot, not the recovered experiment records.
Their matching original settings and seeds remain unavailable.

The older saved correlated DPrivLib CSV contains 0.270661 at p=12,
epsilon=10, whereas the paper prints 27.1 and the fresh run yields
0.518334. **A factor-of-100 conversion is not established as the cause.**
The observed instability and missing original provenance mean this could
not responsibly be fixed by dividing a table cell by 100.

Large unexplained differences remain, including Appliances p=4,
epsilon=1 (paper DPrivLib RMSE 58,800, fresh mean about 103.256),
Superconductivity p=6, epsilon=10 (426.44 versus 21.789), and Covertype
p=24, epsilon=10 (155,000 versus 155.096). The selected fresh replays for
these settings had positive noisy spectra and finite converged solutions.
The exact historical source cannot be inferred from the fresh runs.

## 5. Failures and timeouts are distinct

Both Chen failures reproduce at Taxi p=6, repeat 53. At epsilon=0.5
the first spectral update has minimum eigenvalue -0.001364805; at
epsilon=1 it is -0.0000151805. The implementation explicitly rejects
non-positive matrices rather than silently clipping or reseeding.
Each setting still has 99 successful repetitions.

The other seven incomplete-success cells are BinAgg fits stopped at
the registered 300-second per-fit limit, with 25--97 successful fits
per cell. These timeouts do not show that the algorithm could never
finish. They were not retried under changed limits or pooled into a
success-only mean.

## Scope and checks

- All 89 discrepancy distributions were examined.
- Fifteen DiffPrivLib fits were replayed with instrumentation.
- Two Chen failures were reproduced with the original fresh-validation seeds.
- The RNG behavior was checked with repeated runs.
- No paper values, raw measurements, algorithms, privacy parameters,
  C=4 setting, seeds, or failure outcomes were changed.
- This is a verified partial explanation, not a claim that all 89
  historical discrepancies have a proven cause.
