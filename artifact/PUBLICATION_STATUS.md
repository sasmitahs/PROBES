# Latest status: 28 November 2026

This candidate was published on 28 November 2026 to
https://github.com/sasmitahs/PROBES/tree/artifact-2027-2-validation.
The artifact payload commit is `86f1c5b5fcd14986e8e58c2d124e5b60def21c02`.
The remote branch was verified against the local commit. The repository's
`main` branch and GitHub Pages website were not changed. Original research
files and the previously sealed candidate ZIP remain unchanged.

## Latest validation

The complete fresh cross-check has 913 unique printed empirical cells:

| Status | Cells |
|---|---:|
| Matches paper rounding | 210 |
| Further cells within 5% | 605 |
| Difference above 5% | 89 |
| Contains failed/timed-out repetitions | 9 |

Every setting completed 100 attempts. **Every tested cell has at least
25 successful repetitions**, so the user's requirement of at least one
successful run per setting is met. Failed runs were not replaced or
excluded to create a success-only mean.

Latest files:

- [All fresh cells](validation/every_cell.csv)
- [Disagreements](validation/disagreements.csv)
- [Failed/timed-out settings](validation/failures.csv)
- [Evidence-based diagnosis](validation/DIAGNOSIS.md)
- [Detailed diagnostic measurements](validation/diagnosis.json)
- [Full fresh raw outcomes](validation/raw/)

The earlier `reports/`, `SUBMISSION_STATUS.md`, and original appendix
describe the first saved-evidence audit. Their 360 missing-evidence cells
are **not** missing fresh attempts: the later `validation/` directory
contains those new runs. Historical original-run provenance remains
different from newly generated validation evidence.

## Portable verification

From `artifact/`, with dependencies installed:

```bash
python -B check.py
python -B integrity.py
python -B validation/check_results.py --predictions
```

The last command checks all 15,200 fresh raw records, their checksums,
seed assignments, summaries, and at least one successful saved prediction
per method/setting on regenerated test data. It explicitly tests
functionality, **not** agreement of all means with the paper.

Fresh grids and new outputs remain available via `reproduce.py` and
`run_grid.py`. Historical runner/protocol copies under
`validation/provenance/` document the original local execution; they
are not portable top-level entry points.

## Diagnosis highlights

- Old DiffPrivLib calls relying only on `np.random.seed` can use
  `SystemRandom` internally, so the recorded NumPy seed alone is
  insufficient for replay. The fresh runner passes explicit seeds.
- Rare near-singular noisy regression systems produce extreme errors
  that dominate some averages, despite PSD projection.
- Both Chen failures were reproduced: their first spectral updates are
  non-positive. They still have 99 successful attempts each.
- Several historical values have unresolved provenance. Neither a
  decimal-point correction nor removing outliers is justified.

## GitHub size and licensing

The original 211 MB Year MSD download is omitted from Git tracking to
respect GitHub's 100 MiB per-file limit. The **D5 numeric snapshot is
included**, along with all other benchmark snapshots. Its original
archive can be downloaded when rebuilding a missing snapshot.

No open-source license for the authors' work was invented. The existing
research-code status and third-party notices are retained; licensing
and public dataset redistribution must be settled before presenting
this as an Artifact Available submission. Historical provenance files
contain original local path identifiers; review them before public release.
The candidate does not claim all three artifact badges or full numerical
reproduction.
