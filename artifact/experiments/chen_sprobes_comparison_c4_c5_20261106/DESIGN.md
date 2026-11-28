# Fixed Chen C4/C5 S-PROBES Comparisons

Authorized on 2026-11-06: run Chen et al. for C=4 and C=5 on the
p=6,8,12,15,20,24 settings in the preceding comparison response.
This study does not edit the manuscript or rerun other algorithms.

## Fixed Grid

| Benchmark | Total rows | Training/test | Epsilon | C values |
| --- | ---: | --- | --- | --- |
| Correlated synthetic | 10000p | 8000p/2000p | 1,10 | 4,5 |
| IID synthetic | 10000p | 8000p/2000p | 1 | 4,5 |
| D6 archived-size | 125000 | 100000/25000 | 10 | 4,5 |
| D6 full | 581012 | 464809/116203 | 0.5,1,10 | 4,5 |

There are 84 C/settings cells and 100 fixed attempts in each. The two
archived-size D6 p6/epsilon10 cells are reused unchanged from earlier
audited C4/C5 studies, then independently replayed. Thus there are 8200
new production fits and 200 reused fits. Preflight checks are separate.
No attempts are retried to replace numerical failures.

## Algorithm and Privacy

Use the unchanged engine from the Chen real-data study, implementing
Chen Algorithms 4 and 5 together. C is the multiplier of the existing
appendix-inspired gamma choice, not an algorithm number. Let d=p+1,
B=sqrt(d), K=4, confidence=0.05, and lambda=1/sqrt(T) for T training rows.

gamma = C B K [sigma sqrt(d + log(K/confidence)) + log(K/confidence)] / (T lambda).

Only gamma changes between C4 and C5. Use the same calibrated Gaussian
scale, partitions, normalization, and noise seed for both C values and
all epsilon values of a setting. Beta=min(1e-6,1/T^2); the engine checks
the joint normalized Gaussian bound. C4 and C5 are fixed before fitting,
not selected by test error, and are not certified theorem constants.
Epsilon10 is an analytically checked Gaussian extension outside the
paper's stated alpha<=1 theorem regime.

Privacy is conditional on fixed preprocessing. Train-derived feature
selection and empirical normalization are not accounted for as private
queries. Approximate replace-one Chen and pure add-remove PROBES are
not identical privacy guarantees. Raw seeds and diagnostic records are
research artifacts, not jointly private releases. No PSD repair, hidden
ridge change, prediction clipping, reseeding, or success-only mean.

## Pairing and Metrics

Correlated data use the original external generator (Z@A, not Z@A.T),
data seed 42+10000p, all generated features, split seed 42+p, and the
supplied train-only affine normalizer. The p6 OLS check reproduces
0.029976625155092314. IID uses the supplied per-repeat cell seed and
sequential 80/20 split without an extra affine normalization.
Archived D6 uses the pinned 125000-row parent snapshot and the seed-42
preprocessor. Full D6 uses the valid UCI gzip from the baseline extension,
not the truncated external gzip, and the exact full-D6 baseline helper.
The cover-type classification label is excluded: 53 predictors remain.

Report comparison RMSE as sqrt(mean test MSE) to match the archived CSVs;
separately export mean and sample SD of per-fit RMSE. Every C cell must
have 100 successes for either headline metric. Failed cells retain
success/failure counts and failure stages. Older baseline CSVs are
source-reported, not refit or independently revalidated by this study.
Their values may differ from manuscript transcriptions. Naive splitting
is imported only for IID; missing correlated/D6 values remain NA.

## Execution and Verification

Scientific inputs and both gamma configurations are frozen in protocol.json
before production. The bulk full-D6 snapshot and compact per-repeat raw
records live only in /scratch/shsivaba/chen_sprobes_comparison_c4_c5_20261106.
Scratch retention is not a permanent-backup guarantee.

Run in an independent Slurm batch with eight single-threaded CPU workers,
a nonblocking output lock, and atomic per-repeat resume files. The audit
regenerates every Chen attempt and independently reconstructs the matrices
with SciPy, including failure stages. It checks saved coefficient values,
exact saved-prediction hashes, metrics, data fingerprints, old-source hashes,
and all fixed attempt sets before exporting comparisons. The final check
revalidates hashes and byte-exact exports without running fits again.

Commands from this directory, using the baseline replication .venv:

```bash
../probes_baseline_replication_20261103/.venv/bin/python -B run.py --register
sbatch --wait run.sbatch
../probes_baseline_replication_20261103/.venv/bin/python -B verify.py --check
```