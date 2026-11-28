# Missing Archived-Size Covertype Chen Cells

Explicit user request on 2026-11-07: generate unavailable Chen results and
add verified values to the current manuscript. This study fills only the
twelve existing Chen gaps in the compact archived-size Covertype table.

- C=4, fixed before this run; no C sweep or test-score selection.
- p=1,...,6 at epsilon=0.5; p=12,24 at epsilon=0.1,0.5,1.
- Exactly 100 attempts per setting, repeats 0,...,99; no success retries.
- Frozen parent Chen Algorithms 4/5 engine and appendix calibration.
- Existing D6 snapshot: 125000 records, 53 predictors; seed-42 80/20 split
  gives 100000 training and 25000 test records.
- Train-only Pearson feature selection, train min/max normalization,
  explicit intercept, original-unit test predictions without clipping.
- Parent seed rule `chen-real-v1|D6|p|repeat|42` at every budget.
- Export mean per-fit RMSE and sqrt(mean test MSE) separately; use the former
  for p<=6 and the latter for p=12,24, matching the existing table.
- A setting with any failed attempt has no success-conditioned mean.
  Preserve its failure stages and all failed outcomes.

Preflight checks all twelve real shapes with independent SciPy replay and
matches the first existing archived-size epsilon10 C4 outcome exactly at
p=6,12,24. Production stores complete engine witnesses on scratch.
Verification regenerates all outcomes exactly, independently reconstructs
every spectral/regression step through the parent's SciPy verifier, and
checks coefficients, prediction hashes, raw checksums, and both metrics.

New source and exports live here. Raw traces live only under
`/scratch/shsivaba/chen_covertype_missing_c4_20261107`; scratch retention is
not a permanent backup. Parent sources, protocols, raw results and reference
tables are read-only. Freeze protocol.json before production and refuse drift.

Chen has approximate replace-one privacy conditional on fixed preprocessing,
not end-to-end pure add/remove privacy. The chosen C does not certify the
paper's unspecified theorem constants. Previous C4 selection remains
exploratory; this completion neither removes that caveat nor proves superiority.