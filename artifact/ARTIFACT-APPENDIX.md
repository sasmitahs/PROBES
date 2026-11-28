# Artifact Appendix

**28 November update:** a complete fresh validation grid is included under
`validation/`. It covers all 913 empirical cells with 100 attempts per
setting. There are 815 cells agreeing within 5%, 89 disagreements, and
nine cells with failed/timed-out repetitions. Each cell has at least 25
successful fits. Run `python -B validation/check_results.py --predictions`
to verify the one-success functionality criterion. See
`PUBLICATION_STATUS.md` for current status; the original saved-evidence
checks below remain a separate, earlier verification stage.

Paper title: **PROBES: A Bernstein Simplex Approach to Differentially Private OLS Estimation**

Requested Badge(s):
  - [ ] **Available**
  - [ ] **Functional**
  - [ ] **Reproduced**

This is a local preparation candidate for PoPETs 2027.2 paper 219. Badges
remain unchecked because publication/licensing and the limitations below
are unresolved. It must not be submitted with a claim that all results
have been reproduced.

## Description

This artifact accompanies the accepted PoPETs 2027 paper named above. It
contains Bernstein-cell and sufficient-statistic implementations of
PROBES, Ada-PROBES, and S-PROBES; the supplied AdaSSP, BinAgg, and modified
DiffPrivLib baselines; an independently written implementation of Chen
et al. Algorithms 4--5; joint Laplace/Gaussian baselines; datasets; saved
experiment records; and verification and fresh-experiment commands.

The supplied revised manuscript is retained unchanged. Author metadata
should be taken from the accepted paper; the provided source still uses
an anonymous author heading.

### Security/Privacy Issues and Ethical Concerns

The artifact uses public benchmark data and synthetic data. Its normal
commands do not require root, modify security settings, or launch network
services. Dataset preparation can download public data if local inputs are
missing. Scientific dependencies should be installed in an isolated
environment. Original compressed datasets are retained; extracted numeric
snapshots contain only model features and targets.

Research seeds and noisy intermediates are intentionally released for
reproducibility and are not a jointly private production release. Feature
selection and normalization derived from training data are outside the
reported privacy accounting. Baseline guarantees differ in adjacency and
pure versus approximate DP. Channel-calibration tests do not certify the
entire Chen implementation's privacy composition.

## Basic Requirements

### Hardware Requirements

No GPU or specialized hardware is required. A CPU laptop can run the
focused unit tests and small smoke cases. Full-grid resource requirements
and original hardware specifications have not been established by this
packaging task; no hardware-equivalence claim is made. Reproduction scripts
bound BLAS to one thread and run sequentially. The tensor method is omitted
at p >= 12 in the submission-grid driver.

### Software Requirements

Use Python 3.11.13 on Linux. Direct dependency versions are pinned in
`requirements.txt`; tested versions are recorded in
`reports/environment.json`. BinAgg and DiffPrivLib source distributions are
included under `vendor/`. No learned model or proprietary software is
required by the portable commands.

The optional manuscript build requires pdfLaTeX and its usual scientific
packages; the local rendering was built with TeX Live 2018 and supplied
style dependencies. It is not a venue-font or layout certification.

Dataset snapshots D1--D6 are included under `datasets/`, with source and
preprocessing receipts. See `datasets/README.md`.

### Estimated Time and Storage Consumption

The verified focused suite took approximately 25 seconds in the original
verification environment. The full saved-prediction check and selected
Chen replays took approximately 145 seconds there. These measurements are
not guarantees on other hardware. Installation time depends on network and
wheel availability. Allow at least 4 GB free disk space for the unpacked
artifact, dependencies, and basic checks; full new grids need additional
space. Full fresh-grid runtimes have not been measured.

## Environment

### Accessibility

This candidate is local only and has no public persistent URL yet.
Before submission, publish the license-approved artifact to an appropriate
repository or archive such as GitHub or Zenodo. Provide its public
ARTIFACT-APPENDIX.md link and the accepted paper to the PoPETs artifact
submission site. Do not use this local path as a submission URL.

### Set Up the Environment

After obtaining and extracting the artifact, change to its root and run:

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B integrity.py
```

Integrity verification must report no missing or changed payload files.
The packaged dataset snapshots avoid network access during experiments.

### Testing the Environment

```bash
python -B check.py
python -B prepare_datasets.py
python -B reproduce.py --dataset D2 --p 1 --repeats 3 \
  --methods OLS Ada-P AdaSSP DPrivLib BinAgg Chen Naive-L Naive-G \
  --output runs/environment-check
```

Expect 18 passing tests, six valid dataset receipts, and three completed
repeats with finite metrics for each requested method. The output directory
must not already exist.

## Artifact Evaluation

### Main Results and Claims

#### Main Result 1: Bernstein and Steiner reconstruction

The supplied implementations construct the paper's private OLS moments
and regularized estimators. Focused tests compare explicit cell recovery
against sufficient-statistic-plus-noise implementations using identical
noise, including all supplied Steiner designs. These checks support
implementation equivalence, not a machine-checked proof of every theorem.

#### Main Result 2: Empirical prediction tables

The paper varies feature dimension, privacy budget, sample size, and
dataset, reporting original-unit test RMSE or synthetic test MSE in units
of 10^-3. `audit.py` maps the five empirical tables to saved evidence and
reports every nonmissing numeric cell, including disagreements and absent
evidence. `replay.py` checks stored coefficients against regenerated test
data and reruns selected Chen fits. The limitations prevent a complete
reproduction claim.

### Experiments

#### Experiment 1: Algebra and implementation tests

- Time: approximately 25 compute-seconds in the verified environment.

```bash
python -B check.py
```

Expected: 18 passing tests covering recovered Chen equations, channel
calibration, same-noise Bernstein/Steiner recovery, and audit failure
handling.

#### Experiment 2: Table cross-check and saved-prediction replay

- Time: approximately 145 compute-seconds for replay in the verified
  environment, plus the saved-record aggregation time.

```bash
python -B audit.py
python -B replay.py --all-predictions
```

The cross-check produces `reports/table_crosscheck.csv` and
`reports/crosscheck.json`. It must currently report incomplete coverage,
not a clean pass. The replay verifies 25,900 predictions and reruns 228
Chen fits, with counts and runtime recorded in `reports/replay.json`.
Matching saved predictions does not validate an unrelated historical
table value or prove all mechanisms were rerun.

#### Experiment 3: Fresh table-sized validation grids

- Time: not benchmarked end to end; potentially lengthy.

```bash
python -B run_grid.py --table iid-low --output runs/iid-low --execute
python -B run_grid.py --table realworld --output runs/realworld --execute
python -B run_grid.py --table covertype --output runs/covertype --execute
python -B run_grid.py --table correlated --output runs/correlated --execute
python -B run_grid.py --table iid-high --output runs/iid-high --execute
```

Omit `--execute` to inspect the planned commands. Each setting uses 100
attempts; errors stop execution rather than disappear into an aggregate.
The explicit fresh-validation seeds differ from historical noise seeds.
No blanket 5% agreement claim is made for these unexecuted full grids.

## Limitations

See `SUBMISSION_STATUS.md` and the exhaustive cell-level CSV. Principal
limitations are missing raw provenance for historical D1--D5 baseline
results, summary-only historical cells, numerical discrepancies, and
user-supplied table values without matching recovered run records.
Historical script hashes and paths describe old experiments; portable
commands are the top-level entry points, not every archived script.

The Chen constant C=4 was selected using test RMSE according to the
provided manuscript. This is exploratory test tuning, not an untouched
held-out evaluation or a certified high-probability theorem regime.
The package preserves this fact rather than retuning C.

Public licensing and a persistent artifact URL remain author decisions.
The anonymous source heading and local PDF rendering also require final
submission review. No manuscript values were silently changed to make
checks pass.

## Notes on Reusability

Dataset generators, affine preprocessing, Bernstein/Steiner recovery, and
baseline implementations are separately readable. The fresh runner exposes
dataset, dimension, privacy budget, method selection, and repetition count.
New experiments should write new output directories and keep metric units,
seed policy, preprocessing, privacy assumptions, and provenance explicit.
