# PROBES

**PROBES: A Bernstein Simplex Approach to Differentially Private OLS Estimation**

## Install

Use Python 3.11. The complete runnable package is in `artifact/`.

```bash
git clone --branch main https://github.com/sasmitahs/PROBES.git
cd PROBES/artifact
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Check the installation and datasets

```bash
python -B check.py
python -B integrity.py
python -B prepare_datasets.py
```

All six benchmark dataset snapshots are included.

## Run a small experiment

```bash
python -B reproduce.py --dataset D2 --p 1 --repeats 3 \
  --methods OLS Ada-P AdaSSP DPrivLib BinAgg Chen Naive-L Naive-G \
  --output runs/taxi-small
```

To include S-PROBES, use a supported dimension:

```bash
python -B reproduce.py --dataset iid --p 6 --multiplier 2000 --repeats 3 \
  --methods OLS Ada-P S-P AdaSSP DPrivLib BinAgg Chen Naive-L Naive-G \
  --output runs/iid-small
```

Use a new output directory for each run. Results include coefficients,
seeds, MSE, RMSE, timing, and summary statistics.

## Run a full grid

Preview the commands, then add `--execute` to run 100 repetitions per setting:

```bash
python -B run_grid.py --table realworld --output runs/realworld
python -B run_grid.py --table realworld --output runs/realworld --execute
```

Table options: `realworld`, `iid-low`, `iid-high`, `covertype`, `correlated`.
The grids run sequentially; use a suitable compute allocation for long runs.
No GPU is required.

See [the detailed run instructions](artifact/README.md) for dataset names,
method options, saved-result checks, and the paper build.
