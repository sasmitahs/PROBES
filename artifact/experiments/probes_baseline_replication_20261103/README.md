# PROBES baseline reproduction

This directory uses the supplied `10086_PROBES_A_Bernstein_Simpl_Supplementary Material.zip` without modifying it. It is separate from the manuscript and its twelve-file upload archive. No manuscript result has been replaced by these runs.

## Code and environment

- `supplied/PROBES/`: exact extracted source from the supplied ZIP, excluding macOS metadata. ZIP SHA256: `98f4e41754fea4f9f71d96da3d7ad9069cc8dd6ff0b635ab8fd6f9c09703b7db`.
- `upstream/binagg/`: https://github.com/shuronglin/binagg at `d48d7915880b831d496c7a2b275b645b17fefa09`.
- `upstream/diffprivlib/`: https://github.com/IBM/differential-privacy-library at `0b9110f8b8425415c822ab723bc4a1eaa6c7858a`.
- `upstream/adassp/`: https://github.com/yuxiangw/optimal_dp_linear_regression at `a14dbe53d18281b52a1f4d75ef90d5105f304af9`.
- `.venv/bin/python`: dedicated Python 3.11.13 environment. Exact installed versions are recorded by `audit_replication.py` in `artifacts/environment.freeze.txt` and `artifacts/verification.json`.
- MATLAB: cluster module `matlab/2026a`; Statistics and Optimization toolbox license checks passed. The driver uses unchanged upstream functions.

These are current upstream revisions, not a reconstruction of an unprovided original dependency lock. Source and installed-package provenance must accompany any numerical comparison.

## What is actually being reproduced

1. **Official BinAgg implementation:** complete upstream test suite and unchanged seeded regression/privacy examples. The regression example was replayed twice with exact agreement. Ten real-data tests skip CSV fixtures absent from the upstream checkout. Its examples are not a full reproduction of the paper's tables; the checkout has no full paper experiment driver or complete numerical targets. A separate 2,000-repeat reconstruction of Table 1 at n=1000, d=5, mu=1 is in `artifacts/binagg-paper-ci.*`. All 10,000 coefficient intervals are finite, with coverage 95.35%-96.05%. This recovers near-nominal coverage, not the paper's precise standard deviations. The pre-run protocol states the seed, fixed coefficient vector, fresh-data policy, and count-rescaling assumption. These unspecified original choices prevent an exact replication claim; the naive-CI columns were not reproduced.
2. **Official stock DiffPrivLib:** upstream linear regression tests, deterministic fit replay, and the infinite-epsilon OLS limit. The five original code cells of IBM's linear regression tutorial also executed, with all 100 epsilon scores retained in `artifacts/ibm-tutorial-scores.csv`. Its initial fit emits the expected warning about inferred private bounds; its private noise is unseeded, and there is no saved numerical curve target. The upstream plot's fixed y limits hide extreme negative R2 results, which are preserved in the CSV. These are implementation/tutorial checks, not exact published-figure replication.
3. **Official MATLAB AdaSSP:** a seeded subset of `exp_simulation.m`, using its data generation, `delta=1/n^1.1`, three epsilon values, ten folds, and unchanged `adassp`/`test_recovery` functions. Five original-grid sizes from 40 to 10240 give 300 fold results. The full script goes to 20,971,520 records and eleven methods and has NOT been executed. Its `linreg` comparator includes `+eye(d)`, so it is unit ridge, not plain OLS.
4. **Supplied PROBES comparison:** original i.i.d. runner, epsilon 1, all three sample multipliers, base seed 42, 100 repeats, one raw CSV per dimension. The independent audit compares its MSEs against the archived TMLR i.i.d. table (printed in units of 1e-3), reports all discrepancies, and refuses unexpected missing fits. It does not silently average failed fits away. The correlated, real-world and other epsilon grids have NOT yet been reproduced.

See [RESULTS.md](RESULTS.md) for audited completed dimensions and exact table discrepancies. A runner output alone is not a successful reproduction: completion and numerical agreement are separate claims. Resource failures/timeouts remain in [artifacts/remaining-status.json](artifacts/remaining-status.json) when the remaining-grid driver is used.

## Important implementation distinctions

- Importing `probes` imports the supplied modified DiffPrivLib module, which replaces `diffprivlib.models.linear_regression._construct_regression_obj` globally. Never import it in the process used to evaluate stock DiffPrivLib. The official and supplied checks deliberately run in separate processes.
- The supplied AdaSSP wrapper is not byte-identical to the author's MATLAB implementation: its Gram regularization and symmetric Gaussian noise construction differ. Its numerical results are labeled as supplied-code results, not official AdaSSP reproductions.
- The supplied BinAgg wrapper jitters the intercept column, converts epsilon/delta to GDP, and catches all fitting exceptions. It is not identical to the upstream no-intercept tutorial. Successful wrapper execution is not a privacy certification of those choices.
- The supplied S-PROBES uses a dense recovery map; do not infer sparse implementation memory bounds from this code. All six supplied designs and exact recovered moments passed the local checks.
- Dataset-derived normalization, preserved sample size, adjacency, repeated releases, and fixed research seeds require separate accounting before an end-to-end privacy claim. These raw research artifacts are not jointly private releases.

## Commands

Run from this directory. Keep BLAS thread counts bounded:

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -B -m pytest upstream/binagg/tests -q
.venv/bin/python -B -m pytest upstream/diffprivlib/tests/models/test_LinearRegression.py -q
.venv/bin/python -B check_official_examples.py
.venv/bin/python -B check_supplied.py
.venv/bin/python -B run_ibm_tutorial.py
module load matlab/2026a
matlab -batch "run_adassp_subset"
.venv/bin/python -B audit_replication.py
```

The original benchmark command for each dimension is:

```bash
.venv/bin/python -B supplied/PROBES/experiments/run_synthetic_iid.py \
  --p 6 --iters 100 --eps 1.0 --metric test --base-seed 42 \
  --out "$PWD/artifacts/supplied-iid-p6-100.csv"
```

`run_remaining.py` covers p=2,3,4,5,8,12,15,20,24 with a 1,800-second cap per dimension and skips existing output files, which the audit must then verify. Do not start a second copy while the first is running. It never changes the supplied estimator code. A cap produces a timeout status, not a numerical result or a claim that the algorithm is intrinsically unsuccessful.

The original ZIP remains the authoritative supplied input. Do not overwrite or repack it with these locally added checks or new dependencies.

The completed BinAgg CI attempt was launched inside tmux socket
`probes-binagg-ci-20261103`, session `ci`, using `run_binagg_ci.sh`.
`artifacts/binagg-ci.exit` records its actual exit code. The CI runner refuses
to overwrite an existing protocol/run. Further long experiments should use a
named tmux session, preferably owned by an independent scheduler allocation;
tmux alone cannot preserve a process after its allocation expires.