# Completed matched S-PROBES joint Gaussian tables

The requested experiment completed with 10,000 new fits and independently
replayed coefficients and original-unit test predictions. There are 38
settings, 100 noise repeats per available arm, and 100 arm-level summary rows.

- [Both full comparison tables](REPORT.md)
- [Means, sample SDs, privacy parameters, and variances](output/summary.csv)
- [Frozen protocol and source hashes](output/protocol.json)
- [Verification certificate](output/verification.json)
- [Production and replay log](execution/pipeline.log)

Table 1 uses the archived-size Covertype workload (100,000 training and
25,000 test records). Table 2 uses correlated synthetic data with total
n=10,000p and an 80/20 split. Both use epsilon=1 and 10. Gaussian releases
the entire upper-triangular Gram and cross vector in ONE isotropic Gaussian
mechanism. It does not split epsilon across scalar Gaussian queries.

The Gaussian arm uses analytic calibration at delta=1/n_total^2. At p=24,
the exact SS count is K=350, including the intercept and noisy count.
For the correlated epsilon=1 setting, Laplace per-coordinate sum variance
is 245,000 and analytic Gaussian variance is 13,186.515818. The looser
classical Gaussian bound is 17,499.952369. The user's rough calculation
576*ln(1.25*240000^2) is 14,399.960807; it omits constants and uses p^2
instead of the unique SS count. These are noise variances for individual
SS sums, not total vector variance or test prediction variance.

The comparison accepts approximate DP for Gaussian versus pure DP for
Laplace/S-PROBES. Preprocessing and feature selection are data-dependent
and not privacy-accounted; guarantees are conditional on fixed public
bounds/preprocessing. Repeats reflect noise variation on fixed datasets.
No significance or uniform S-PROBES dominance is claimed. The manuscript
and prior experiment inputs were unchanged, confirmed by hashes.

To replay existing fits without generating new experiments, from this
directory:

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /home/shsivaba/projects_dpmacadam/copilot/results/probes_baseline_replication_20261103/.venv/bin/python \
  -B run.py verify
```

Replay checks frozen sources, every stored coefficient, all direct test
RMSEs, the Gaussian privacy equation, and source S-PROBES cell identities.
It regenerates only derived reports and the verification certificate.
Production and the launcher refuse to overwrite an existing output.