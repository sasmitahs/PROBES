# Predeclared Compact Covertype Expansion

## Authorized Scope

Only p=8,15,20, epsilon=1,10, Chen C4 and supplied S-PROBES: twelve
method-cells, exactly 100 fixed attempts per cell. TMLR's complete dimension
set is 1,2,3,4,5,6,8,12,15,20,24; existing rows are historical and unchanged.
S-PROBES is undefined at p=1..5 in the supplied model dictionary; retain
dashes, never pad. Other-method entries for new rows remain unavailable.
No manuscript, PDF, ledger, old source, old raw data, or full-D6 experiment
is written or executed. No downloads or baseline/naive trials.

## Population and Metrics

Use only chen_realworld_20261105/prepare.inputs('D6') and prepare.prepared:
125000 saved rows, 53 candidate predictors, seed-42 100000/25000 split,
train-only absolute Pearson feature selection and unit-cube normalization,
p selected predictors plus intercept, unclipped test predictors, elevation
predictions in original units. OLS anchors p6=187.495615877,
p12=171.574997806, p24=141.179722628, tolerance 1e-8.

Headline for all six new rows is sqrt(mean test MSE). Also export mean
per-draw RMSE, mean MSE, sample SD of RMSE, attempts, successes and failures.
As explicitly requested, averages use successful attempts only. Zero
successes yields null. All failures are retained; no replacement, reseeding,
retry-until-success, parameter tuning or failure-triggered estimator change.

## Chen

Use the unchanged parent engine, appendix_c1 configuration, gamma multiplied
by exactly four. C4/C5 label gamma choices, not Algorithms 4 versus 5; both
algorithms execute sequentially. Seed is the big-endian first eight bytes
of SHA256('chen-real-v1|D6|p|repeat|42'), repeat=0..99, shared across epsilon.
Import exactly 300 archived C4 epsilon10 outcomes from
chen_sprobes_comparison_c4_c5_20261106 after original audit hash, checksum,
protocol, population fingerprint, configuration, seed and metric checks.
Run only 300 new epsilon1 production fits. Replays are validation, not new
independent production observations. Preserve inherited approximate
replace-one calibration and epsilon10 analytic extension caveats.

## S-PROBES

Run 600 new production fits: no eligible compact-population extension
witnesses were established. Existing extension production_d6 protocol
declares total 581012, so those runs are explicitly excluded.
Use supplied PROBES/probes/sprobes.py models, including actual larger-block
designs. Validate each unordered pair appears once and diagonal blocks
partition predictors. This is stabilized ridge, not an unregularized solve.

Use extension seed convention with THIS population total:
base=_cell_seed(42,p,125000//p,repeat), method seed=first four bytes of
SHA256(str(base)+':S-PROBES'), little endian. RandomState(seed) generates
model.N Laplace variables of scale model.M/epsilon. This matches the
extension algorithmically and deterministically, not its full-D6 seeds.
Exact moments are computed by extension mechanisms.exact_moments; supplied
model.gram_from_cells maps noise and model.ridge_solve solves. Since recovery
is linear, exact moments replace only noiseless cell construction. Preflight
checks a random fixture for all six models and full 100000-row compute_cells
for each new p at first draw of both epsilon values, against the full model
and actual extension.fit. No change to ridge, block sizes or noise law.

## Freeze, Audit and Execution

Unit tests and real-data preflight precede immutable protocol registration.
Freeze local scientific sources/tests/design/launchers, parent sources,
supplied model/design/normalization/seed/extension code, D6 snapshot and
receipt, original comparison protocol/audit and all 300 imported records.
No frozen source changes after registration; any failure stops the pipeline.

Run one independent Slurm batch with named tmux socket and session. Three
worker processes, each single-threaded OMP/OpenBLAS/MKL. Parent-independent
S-PROBES audit regenerates all noise, recovers it by block/cell enumeration
without model recovery matrices, recomputes moments by coordinate dot
products, and uses SciPy eigvalsh/solve. Chen regenerates full witnesses and
uses the existing independent SciPy parent replay. Check every coefficient,
saved prediction hash and metric; regenerate exports twice byte-exact.
Predeclared tolerances: preflight full cells moments rtol2e-11/atol2e-7,
coefficients rtol2e-9/atol2e-9; audit coefficients rtol2e-8/atol2e-9,
predictions rtol2e-8/atol2e-5, RMSE rtol2e-8/atol2e-7. Chen parent internal
replay tolerance remains unchanged (rtol2e-8/atol2e-10).

Manuscript/PDF/ledger hashes are execution provenance ONLY, excluded from
scientific equality checks because concurrent edits are allowed. No writes
to those artifacts. Store raw witnesses only in dedicated scratch
/scratch/shsivaba/covertype_tmlr_dimensions_20261107. Scratch is the sole raw
copy and its retention is not a permanent-backup guarantee. Source, protocol,
preflight, checked reports, runtime and completion receipt stay in this study.

Research witnesses are not DP releases. Feature selection and bounds are not
end-to-end privately accounted. Privacy models differ between methods.
Inherited C4 is exploratory, not theorem-constant certification. Comparisons
are descriptive, not new significance or superiority claims.