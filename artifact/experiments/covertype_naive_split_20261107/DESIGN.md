# Isolated Covertype Naive Equal-Budget Split

Scope: only this study directory. No manuscript, ledger, existing experiment,
frozen parent source, or parent protocol writes. No downloads or other experiments.

## Population

Reuse chen_realworld_20261105/prepare.py inputs('D6') and prepared(), exactly as
chen_covertype_missing_c4_20261107: pinned 125000-row Covertype elevation population,
seed-42 100000/25000 split, training-correlation-selected top p features, training-only
min/max normalization. Test predictions are not clipped and are converted back to
original elevation units. p = 1,2,3,4,5,6,12,24; epsilon = 1,10.
OLS p6/p12/p24 must agree within 5e-7 with 187.495616/171.574998/141.179723.

## Mechanism

Directly import probes_popets_revision_20261102/evaluate.py split_laplace and its
mechanism.py ridge_solve. This is the existing spectral-regularized scalar workload,
NOT the distinct unregularized extension/run_extension.py Naive-equal-budget solver.
With an intercept, K=(p+1)(p+4)/2 unique scalar queries: upper triangle of X'X
(including the single count at [0,0]), then X'y. Each gets epsilon/K, sensitivity 1,
independent Laplace scale K/epsilon. Copy the noisy upper triangle to the lower.
Use exactly rho=sqrt(2)*K/epsilon and shift=rho+max(0,-lambda_min(noisy Gram)).
No additional clipping, tuning, retries, or alternate solver on failure.

## Frozen Draws and Metrics

Register source/data hashes and all 1600 seeds before production. Reuse the revision
seed convention with data seed 42 and Split-Laplace method index 4:
SeedSequence([219,42,p,int(epsilon*100),repeat,4]).generate_state(1)[0], default_rng,
repeat=0..99. Exactly 100 attempts per cell; no replacement draws. Export both
mean(sqrt(MSE)) and sqrt(mean(MSE)) over successful attempts, counts and failure stages.
If zero successes, metrics are null. Table-compatible metric: mean RMSE for p<=6;
sqrt(mean MSE) for p12/24. Neither metric is silently substituted for the other.

## Validation and Execution

Before registration: unit tests on all 16 shapes/budgets, seed uniqueness,
nonfinite/solve failure paths, conditional aggregation, and actual loader/OLS anchors.
Record full sufficient statistics, noise vectors, coefficients and every test prediction.
Audit: independently reconstruct sufficient statistics with einsum, verify data arrays,
regenerate noise, rebuild the symmetric noisy matrix with explicit scalar indexing,
SciPy eigendecomposition and positive-definite solve, BLAS prediction, fsum MSE.
Tolerances: coefficients rtol2e-9/atol2e-10; predictions rtol2e-9/atol2e-6;
MSE rtol2e-9/atol1e-7. Failures must also reproduce independently.
Repeat audit with byte-exact CSV/JSON/Markdown comparison. Hash protected artifacts
before and after; report drift without reverting concurrent user edits.

Use existing baseline-replication Python 3.11 environment; single BLAS thread,
one CPU Slurm batch with named tmux session, wait-for completion channel (no polling).
All witnesses stay here; expected size under 400 MB. Raw summaries, fixed noise seeds,
and test witnesses are research artifacts, NOT a jointly private release. The scalar
mechanism's add/remove guarantee is conditional on fixed bounds/selection; train-derived
preprocessing is not separately privatized. This is not an end-to-end privacy certification.