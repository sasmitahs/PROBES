# Benchmark snapshots

Each `D1.npz` through `D6.npz` contains numeric `features`, numeric `target`,
and string `names` arrays. Load with `numpy.load(..., allow_pickle=False)`.
`manifest.json` pins SHA-256, dimensions and dataset names; `verify.py`
checks it before using the data.

| ID | Source | Rows | Predictors | Training / test |
|---|---|---:|---:|---:|
| D1 | California Housing | 20,640 | 8 | 16,512 / 4,128 |
| D2 | NYC Yellow Taxi, January 2022 | 1,250 | 8 | 1,000 / 250 |
| D3 | Appliances Energy | 19,735 | 25 | 15,788 / 3,947 |
| D4 | Superconductivity | 21,263 | 81 | 17,010 / 4,253 |
| D5 | Year Prediction MSD | 62,500 | 90 | 50,000 / 12,500 |
| D6 | Covertype, elevation target | 125,000 | 53 | 100,000 / 25,000 |

The real-world train/test split uses seed 42. Feature selection uses the
training data's absolute Pearson correlations. Min/max normalization is
fitted on training data; predictions are evaluated in original units.
D3 excludes `date`, `rv1`, and `rv2`; D6 uses elevation as target and
excludes the classification label.

The bundled numeric snapshots preserve the sampled row order of the
experiment; downloading a new source version or resampling independently
is not a substitute for these pinned inputs.

Sources:

- [California Housing](https://ndownloader.figshare.com/files/5976036), processed by scikit-learn.
- [NYC Taxi](https://d37ci6vzurychx.cloudfront.net/trip-data/yellow_tripdata_2022-01.parquet).
- [Appliances Energy](https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction).
- [Superconductivity](https://archive.ics.uci.edu/dataset/464/superconductivty+data).
- [Year Prediction MSD](https://archive.ics.uci.edu/dataset/203/yearpredictionmsd).
- [Covertype](https://archive.ics.uci.edu/dataset/31/covertype).

Synthetic inputs are generated locally from the included IID and correlated
generators. The correlated generator preserves the original code's `Z @ A`
orientation and fixed per-dimension seed; it is not replaced with a different
randomly equivalent generator.

Original provider terms and attribution remain applicable to the data.
