# PROBES: PoPETs 2027.2 artifact candidate

**Latest update:** the full fresh 913-cell check is now complete: 815 cells
agree within 5%, 89 disagree, and nine contain failures/timeouts. Every cell
has at least 25 successful repetitions. See
[PUBLICATION_STATUS.md](PUBLICATION_STATUS.md) and
[the diagnosis](validation/DIAGNOSIS.md).
The older `reports/` statistics below concern saved-evidence verification,
not the subsequent fresh experiment grid in `validation/`.

**Not yet ready to submit as a fully reproduced artifact.** Read
[SUBMISSION_STATUS.md](SUBMISSION_STATUS.md) before uploading. The package
preserves the revised manuscript supplied on 27 November 2026. No research
result or original workspace file was overwritten.

## Contents

- `paper/`: unchanged supplied LaTeX, associated table images and editable
  table sources, and a separate paragraph-safe build wrapper.
- `datasets/`: all six deterministic dataset snapshots (`D1.npz` through
  `D6.npz`), preprocessing receipts, and public source downloads.
- `experiments/`: supplied PROBES/Ada-PROBES/S-PROBES implementations,
  recovered Chen implementation, original experiment scripts, raw records,
  protocols, and exports.
- `legacy/`: original real-world/correlated generators and historical CSVs.
- `recorded/`: previously scratch-only records, copied into the artifact.
- `vendor/`: pinned BinAgg and DiffPrivLib source distributions.
- `reports/`: cell-by-cell cross-check, prediction replay, environment,
  and fresh smoke-test results.
- `provenance/`: original source hashes, recovery provenance, and packaging
  changes. Historical paths are identifiers, not required runtime locations.

Use the top-level commands below. Historical experiment scripts and READMEs
are retained as provenance; some refer to old machine paths, missing jobs,
or superseded experimental scopes. They are **not** the portable entry points.

## Environment and quick check

Python **3.11.13** was used for verification. The current environment evidence
is in [reports/environment.json](reports/environment.json).

```bash
python3.11 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python -B check.py
python -B integrity.py
python -B audit.py
```

The focused test suite has 18 tests. `audit.py` writes
`reports/table_crosscheck.csv` and `reports/crosscheck.json`; an incomplete
report is not a successful reproduction. For a strict submission gate:

```bash
python -B audit.py --require-complete
```

That command intentionally exits nonzero while evidence gaps, excessive
disagreements, or summary-only historical evidence remain.

## Offline data and replay

All six snapshots are included; no network is required for normal replay.
`prepare_datasets.py` verifies them and writes a combined inventory. If a
snapshot is deliberately removed along with its matching JSON receipt, the
same command rebuilds it from the included source download; public downloads
are used only if those source files are also absent.

```bash
python -B prepare_datasets.py
python -B replay.py --all-predictions
```

The verified run checked **25,900 saved predictions** on regenerated test
data and reran **228 Chen fits**. This is not a fresh execution of every
historical fit. See [reports/replay.json](reports/replay.json).
Installation also passed in a new virtual environment. Tests, data loading,
a fresh smoke run, and full prediction replay succeeded offline from another
working directory with Python audit hooks denying original research paths;
see [reports/isolation.json](reports/isolation.json).

## Fresh experiments

These commands write new outputs and refuse to overwrite a directory.
They retain the paper's preprocessing and mechanisms but use an explicitly
separate deterministic noise-seed policy. They are validation runs, not
claims of byte-identical historical noise replay.

```bash
python -B reproduce.py --dataset D2 --p 1 --repeats 3 \
  --methods OLS Ada-P AdaSSP DPrivLib BinAgg Chen Naive-L Naive-G \
  --output runs/smoke-taxi
python -B reproduce.py --dataset iid --p 6 --multiplier 2000 --repeats 3 \
  --methods OLS Ada-P S-P AdaSSP DPrivLib BinAgg Chen Naive-L Naive-G \
  --output runs/smoke-iid
```

The output includes coefficients, seeds, MSE, RMSE, calibration for Chen and
the joint-noise baselines, timing, and aggregate means. Missing/nonfinite
fits fail the command explicitly; no success-only aggregate is produced.

List a full 100-repeat grid first, then opt into execution:

```bash
python -B run_grid.py --table realworld --output runs/realworld
python -B run_grid.py --table realworld --output runs/realworld --execute
```

Other table selectors: `iid-low`, `iid-high`, `covertype`, `correlated`.
These full fresh grids have **not** all been executed during packaging.
They run sequentially with one BLAS thread and can take substantially
longer than smoke checks. Do not run them on a shared login node without
an appropriate allocation. No GPU is required.

## Paper

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error build.tex
pdflatex -interaction=nonstopmode -halt-on-error build.tex
pdflatex -interaction=nonstopmode -halt-on-error build.tex
```

`build.pdf` is the 22-page local rendering, not a new scientific revision.
The pasted `main.tex` has a paragraph inside a revision-color macro that
fails under the available LaTeX installation. `build.tex` makes only that
macro paragraph-safe, without changing `main.tex`. Local fallback fonts and
layout warnings remain; use the accepted camera-ready PDF for the actual
submission if its rendering differs.

## Submission and licensing

See [ARTIFACT-APPENDIX.md](ARTIFACT-APPENDIX.md) and
[LICENSE-NOTICE.md](LICENSE-NOTICE.md). No license for the authors' code
was invented, and nothing was published or uploaded. The authors must
approve licensing, provide a persistent public repository/archive URL,
and resolve or disclose the reproduction gaps before submission.
