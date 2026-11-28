# PROBES

**PROBES: A Bernstein Simplex Approach to Differentially Private OLS Estimation**

One self-contained package for PROBES, Ada-PROBES, S-PROBES, Chen et al.
Algorithms 4--5, AdaSSP, BinAgg, fixed DiffPrivLib, and joint Naive-L/G.
Chen is our implementation of the published equations and uses `C=4`.

## 1. Install

Use Python 3.11 on Linux. No GPU or MATLAB is needed.

```bash
git clone --branch main https://github.com/sasmitahs/PROBES.git
cd PROBES
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

All six numeric datasets and the recorded results are included. Installing
dependencies requires network access; normal table generation does not.

## 2. Verify the installation

```bash
python -m pytest -q
python verify.py
python verify.py --predictions
```

The verification checks dataset hashes, all 15,200 recorded repetitions,
and the 913 printed empirical cells. `--predictions` additionally recomputes
at least one saved successful prediction for each method/setting.

## 3. Generate every table

```bash
python tables.py --table all --mode recorded --out output/tables
```

This produces **14 LaTeX tables**, plus CSVs for numerical tables.
Tables 5--9 are aggregated from the included 100-attempt records. Analytical
tables are computed from formulas; symbolic tables are rendered from their
included source. This command does not run new experiments.

### One command per paper table

| Paper table | Contents | Generate from included inputs |
|---|---|---|
| 1 | Bernstein cell counts | `python tables.py --table 1` |
| 2 | PROBES versus DP-RSS variance, p=1 | `python tables.py --table 2` |
| 3 | PROBES/joint-Laplace variance ratios | `python tables.py --table 3` |
| 4 | Dataset sizes and dimensions | `python tables.py --table 4` |
| 5 | D1--D5 real-world RMSE | `python tables.py --table 5` |
| 6 | Low-dimensional IID MSE, three sample sizes | `python tables.py --table 6` |
| 7 | Covertype RMSE | `python tables.py --table 7` |
| 8 | Correlated synthetic RMSE | `python tables.py --table 8` |
| 9 | Higher-dimensional IID MSE | `python tables.py --table 9` |
| 10 | Six p=1 Bernstein cells | `python tables.py --table 10` |
| 11 | p=1 recovery weights and variances | `python tables.py --table 11` |
| 12 | S-PROBES block-size variants | `python tables.py --table 12` |
| 13 | PROBES/S-PROBES variances at p=6 | `python tables.py --table 13` |
| 14 | Marginal sufficient-statistic noise variances | `python tables.py --table 14` |

Default output directory: `output/`. Add `--out DIRECTORY` to choose another.
Tables 10, 12, and 14 are symbolic and produce LaTeX only. Table 4 reports
both the paper's raw dimensions and the predictor counts after exclusions.
Table 13 computes exact variance coefficients before rounding.

To build a table PDF, install pdfLaTeX with `booktabs`, `graphics`, and
the standard LaTeX tools, then run:

```bash
cd output/tables
pdflatex -interaction=nonstopmode -halt-on-error table5.tex
```

## 4. Rerun experiments from data

Use `--mode fresh` for new model fits rather than aggregating saved records.
All methods in the selected table are included automatically.

Start with a small Taxi setting:

```bash
python tables.py --table 5 --mode fresh --dataset D2 --p 1 \
  --epsilon 1 --repeats 3 --out runs/taxi-smoke
```

Exercise S-PROBES and the other methods on IID data:

```bash
python tables.py --table 9 --mode fresh --p 6 \
  --repeats 3 --out runs/iid-smoke
```

Full 100-attempt reproductions:

```bash
python tables.py --table 5 --mode fresh --out runs/table5
python tables.py --table 6 --mode fresh --out runs/table6
python tables.py --table 7 --mode fresh --out runs/table7
python tables.py --table 8 --mode fresh --out runs/table8
python tables.py --table 9 --mode fresh --out runs/table9
```

Or run the complete set, including the analytical tables:

```bash
python tables.py --table all --mode fresh --out runs/all
```

Full grids are long CPU jobs: use a suitable compute allocation. The runner
is sequential and limits BLAS to one thread. The default per-fit timeout
is 300 seconds; set `--timeout SECONDS` before beginning a run if needed.

Rerun the **same command** to resume recorded repetitions after interruption.
Source hashes, selections, repetition count, and timeout must remain unchanged.
Use a new directory to change those settings. Do not run two processes
against the same output directory.

### Outputs and metric conventions

- `tableN.csv`: long-form metrics, counts, and sample standard deviations.
- `tableN.tex`: wide numerical table.
- Fresh runs also save `tableN_protocol.json` and per-repeat files under
  `tableN_raw/`, including seeds, coefficients, timing, and outcomes.
- Real-world and correlated entries use mean per-fit test **RMSE**.
- IID entries use mean test **MSE multiplied by 1,000**.
- `---` means the method is not part of that table setting.
- `NA` means at least one fit failed; individual outcomes remain available.
  No success-only mean is substituted. A fresh command with failures exits
  nonzero after saving its records and table.

The included archives are deterministic validation runs, not a claim of
bit-identical historical paper draws. Re-running uses the same explicit
validation seed policy. Data selection and normalization are unchanged.

## Layout

```text
probes/       Methods, Chen implementation, and moment recovery
utils/        Normalization and synthetic generators
data/         Six numeric snapshots and their checksum manifest
tables/       Table settings and three symbolic table sources
results/      Five compressed result archives and comparison CSV
vendor/       Pinned BinAgg and DiffPrivLib dependencies
tests/        Focused reproduction checks
benchmark.py  Shared data preparation and estimator dispatch
tables.py     All-table generation and fresh experiments
verify.py     Dataset and saved-result verification
```

See [data/README.md](data/README.md) for dataset provenance and
[LICENSE-NOTICE.md](LICENSE-NOTICE.md) for licensing.
