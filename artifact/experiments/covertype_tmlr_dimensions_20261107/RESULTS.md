# Compact Covertype TMLR Dimension Expansion

COMPLETED: 12 method-cells, 900 new fits and 300 unchanged imported Chen C4 fits.
100000 training / 25000 test rows from the existing 125000-row, 53-predictor snapshot.
Each cell has exactly 100 fixed attempts, no replacement or retries. All failed draws are retained.
Aggregates condition on successful attempts; zero successes gives null. Headline is sqrt(mean MSE),
not mean RMSE. Both are exported in cells.csv, in original elevation units.

| p | Epsilon | OLS | Chen C4 | Successes | S-PROBES | Successes |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 8 | 1 | 182.753060323 | 205.973890189 | 100/100 | 183.150956658 | 100/100 |
| 8 | 10 | 182.753060323 | 183.966672869 | 100/100 | 182.757277367 | 100/100 |
| 15 | 1 | 161.073904305 | 215.832094255 | 100/100 | 175.450776569 | 100/100 |
| 15 | 10 | 161.073904305 | 167.762954757 | 100/100 | 161.199088392 | 100/100 |
| 20 | 1 | 149.679487355 | 232.236495930 | 100/100 | 220.171093710 | 100/100 |
| 20 | 10 | 149.679487355 | 160.898648862 | 100/100 | 150.040287765 | 100/100 |

## Scope and Interpretation

TMLR dimensions are 1,2,3,4,5,6,8,12,15,20,24. Only previously missing p=8,15,20 rows are added here.
Existing p=1..6,12,24 rows and historical S-P3 values are not rewritten or re-estimated.
Supplied S-PROBES is undefined at p=1..5: retain dashes, with no padding or invented models.
Other methods in these new rows are unavailable: retain dashes; no baseline or naive trials ran.
S-PROBES uses the supplied stabilized ridge model and exact supplied larger-block designs.
The extension seed convention uses the compact total 125000, not its old full-D6 total 581012.
Earlier full-D6 S-PROBES witnesses are incompatible and were not imported.
Chen C4 means gamma multiplied by four, with Algorithms 4 and 5 executed sequentially.
C4 was inherited from exploratory work; unknown theorem constants are not certified.
Chen approximate replace-one and S-PROBES pure add/remove guarantees are not identical.
Train-derived feature selection and normalization are not end-to-end privately accounted.
Epsilon10 Chen uses the existing analytic Gaussian extension beyond the stated alpha<=1 regime.
Seeded witnesses are research artifacts, not private releases. No superiority or significance claim.

## Verification

Unit tests and full compute_cells real-data first-draw preflight precede source/data/design freeze.
All 600 Chen outcomes were regenerated and independently replayed with the parent SciPy verifier.
All 600 S-PROBES Laplace draws were regenerated, recovered without supplied recovery matrices,
and solved with SciPy; all saved coefficient predictions and metrics were checked.
All 300 imported Chen records match original checksum, protocol, data fingerprint, seed, C4 and metric.
Scientific hashes exclude manuscript/PDF/ledger metadata; those are recorded separately and never edited.
Raw witnesses are solely in /scratch/shsivaba/covertype_tmlr_dimensions_20261107; retention is not a permanent backup.
See [cells.csv](cells.csv), [audit.json](audit.json), [protocol.json](protocol.json),
[preflight.json](preflight.json), [DESIGN.md](DESIGN.md), and [execution/runtime.json](execution/runtime.json).
