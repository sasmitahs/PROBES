# Artifact Appendix

Paper title: **PROBES: A Bernstein Simplex Approach to Differentially Private OLS Estimation**

Requested Badge(s):
- [ ] Available
- [ ] Functional
- [ ] Reproduced

## Description

The artifact contains the regression mechanisms, six benchmark snapshots,
synthetic generators, recorded runs, and commands for all 14 tables.
The [README](README.md) is the single installation and execution guide.
Badge selection is left to the authors; it is not inferred from execution.

### Security/Privacy Issues and Ethical Concerns

The code runs public benchmarks locally without root access or network
services. Research seeds and intermediate results are included for replay;
they are not a jointly private production release. Training-derived
preprocessing is outside mechanism privacy accounting.

## Basic Requirements

### Hardware Requirements

A CPU machine is sufficient for tests and recorded-table generation.
No GPU or specialized hardware is required. Full fresh grids should run
in an allocated compute job; some fits take several minutes.

### Software Requirements

Python 3.11; pinned dependencies in `requirements.txt` and
`requirements.lock.txt`; BinAgg and DiffPrivLib sources in `vendor/`.
Optional PDF rendering needs pdfLaTeX, booktabs, graphics and standard
LaTeX tools. All six dataset snapshots are bundled.

### Estimated Time and Storage Consumption

Small tests and recorded tables take seconds to minutes; full fresh
grids can take hours. Allow 2 GB for the package, environment and basic
outputs, plus additional space for fresh runs. The full-grid driver is
sequential, with one BLAS thread.

## Environment

### Accessibility

https://github.com/sasmitahs/PROBES/tree/main

### Set Up the Environment

Follow README Section 1 to clone and install the pinned requirements.

### Testing the Environment

Run `python -m pytest -q`, `python verify.py`, and
`python verify.py --predictions`.

## Artifact Evaluation

### Main Results and Claims

The code exercises Bernstein/Steiner moment reconstruction, private OLS
estimators, and empirical prediction metrics. Table-by-table commands
and metric units appear in README Section 3.

### Experiments

Use `python tables.py --table all --mode recorded` to generate every table
from bundled inputs. Use `--mode fresh` to fit empirical Tables 5--9 from
data. Analytical and symbolic tables do not require Monte Carlo experiments.
Per-table and reduced-size commands are in README Sections 3 and 4.

## Limitations

Recorded and fresh means use explicit validation seeds rather than
recovered historical noise draws. Recorded counts and paper/fresh values
remain in `results/comparison.csv`. Failed repetitions are retained and
never averaged away; one successful execution is not a numerical-agreement
certificate. Symbolic tables are rendered from included source, not
machine-checked proofs. Licensing is described in `LICENSE-NOTICE.md`.

## Notes on Reusability

The estimator package, data preparation and table runner are separate.
Use fresh output directories when changing dimensions, budgets, seeds or
other experimental settings; keep the included snapshots and result archives
unchanged for comparison.
