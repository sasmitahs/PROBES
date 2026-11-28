# PROBES: running the artifact

Run the commands below from the `artifact/` directory.

## Environment

Python 3.11.13 was used for testing. Dependencies are pinned in
`requirements.txt` and `requirements.lock.txt`.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -B check.py
python -B integrity.py
```

`check.py` runs the focused test suite. `integrity.py` checks the packaged
file hashes.

## Datasets

The six numeric snapshots are included under `datasets/`. Verify or prepare
them with:

```bash
python -B prepare_datasets.py
```

| Name | Dataset |
|---|---|
| `D1` | California Housing |
| `D2` | NYC Yellow Taxi |
| `D3` | Appliances Energy |
| `D4` | Superconductivity |
| `D5` | Year Prediction MSD |
| `D6` | Covertype, with elevation as the target |
| `iid` | Generated independent synthetic data |
| `correlated` | Generated correlated synthetic data |

Normal runs use the included snapshots offline. Rebuilding a removed
snapshot may download a missing source archive; the original large Year
MSD archive is not stored in Git, but its numeric D5 snapshot is included.

## Run experiments

Small real-world example:

```bash
python -B reproduce.py --dataset D2 --p 1 --epsilon 1 --repeats 3 \
  --methods OLS Ada-P AdaSSP DPrivLib BinAgg Chen Naive-L Naive-G \
  --output runs/taxi-small
```

Synthetic example including S-PROBES:

```bash
python -B reproduce.py --dataset iid --p 6 --multiplier 2000 \
  --epsilon 1 --repeats 3 \
  --methods OLS Ada-P S-P AdaSSP DPrivLib BinAgg Chen Naive-L Naive-G \
  --output runs/iid-small
```

Options:

- `--p`: number of predictors.
- `--epsilon`: privacy-budget parameter.
- `--multiplier`: synthetic total sample size divided by `p`.
- `--repeats`: number of repetitions; use `100` for a full setting.
- `--methods`: any supported methods listed in the examples.
- `--output`: a new directory; existing directories are not overwritten.

S-PROBES supports `p=6,8,12,15,20,24`. The grid runner omits Ada-PROBES at
`p>=12`. Chen uses `C=4`. Runs save deterministic validation seeds,
coefficients, test MSE/RMSE, timing, and summary statistics. These fresh
seeds are distinct from the historical experiment seeds.

The runner stops explicitly if a fit fails; it does not create a mean
from only successful fits.

## Full grids

Preview without executing:

```bash
python -B run_grid.py --table iid-low --output runs/iid-low
```

Execute 100 repetitions per setting:

```bash
python -B run_grid.py --table realworld --output runs/realworld --execute
python -B run_grid.py --table iid-low --output runs/iid-low --execute
python -B run_grid.py --table iid-high --output runs/iid-high --execute
python -B run_grid.py --table covertype --output runs/covertype --execute
python -B run_grid.py --table correlated --output runs/correlated --execute
```

These are CPU workloads using one BLAS thread. Full grids may take hours;
run them in a suitable compute allocation rather than a shared login node.

## Check saved results

```bash
python -B validation/check_results.py
python -B validation/check_results.py --predictions
python -B replay.py --all-predictions
python -B audit.py
```

The first command checks saved fresh records, seeds, and summaries.
`--predictions` also recomputes at least one successful prediction per
method/setting. `replay.py` checks archived predictions and selected Chen
fits. `audit.py` writes the saved-evidence comparison to `reports/`.
These commands read recorded outcomes; fresh experiments use the runners above.

## Build the paper

With pdfLaTeX and the required LaTeX packages installed:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error build.tex
pdflatex -interaction=nonstopmode -halt-on-error build.tex
pdflatex -interaction=nonstopmode -halt-on-error build.tex
```

The output is `build.pdf`. Use `build.tex`, which provides the formatting
wrapper for the included manuscript.

## Directory guide

- `datasets/`: numeric benchmark snapshots and preparation receipts.
- `experiments/`: original method implementations and experiment code.
- `legacy/`: original data generators and loaders.
- `vendor/`: bundled baseline dependencies.
- `recorded/`: archived experiment records.
- `validation/`: fresh-run records and verification tools.
- `reports/`: generated checks and summaries.
- `provenance/`: source hashes and packaging records.
- `paper/`: manuscript source and required assets.

Use the top-level commands in this README; archived scripts may refer to
the original machine or scheduler.
