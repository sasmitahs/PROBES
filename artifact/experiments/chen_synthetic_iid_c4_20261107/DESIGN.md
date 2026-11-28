# Retained IID Table: Chen C4 Completion

Explicit user authorization: run Chen for the existing experiments and add it to
the table; latest status question specifically identifies the IID settings.

The retained manuscript table `tab:synthetic_iid_combined` has p=1,...,6 and total
n=2000p,5000p,10000p at epsilon=1. Its metric is mean test MSE over 100 attempts,
displayed in units of 10^-3. Historical baseline values and their ranking marks
are preserved, not refit or replaced by a different baseline export.

Use the unchanged supplied generator: Uniform(0,1) features, response
clip(0.2+(0.6/p)*sum(x)+N(0,0.03^2),0,1), seed
`_cell_seed(42,p,multiplier,repeat)` and the supplied sequential 80/20 split.
The data are already on the public unit cube; no additional train-min/max
transformation is introduced. The source runner, rather than a shuffled split
or a new normalization recipe, controls these additions. Historical baseline
replication has known numerical differences; this is not an assertion that
every historical baseline number was independently reproduced.

Run the unchanged `chen_realworld_20261105/engine.py` Algorithms 4 and 5 together,
using the existing appendix-inspired gamma rule times C=4. Lambda=1/sqrt(n_train),
four epochs, confidence delta=0.05, bound=sqrt(p+1), and nominal privacy delta
min(1e-6,n_train^-2) remain unchanged. C4 was chosen in earlier exploratory
test-error comparisons, is unranked here, and does not certify unknown theorem
constants. Chen's approximate replace-one guarantee is not PROBES' pure
add/remove guarantee. Research seeds and full witnesses are not DP releases.

Exactly 100 fixed attempts per cell. Use the previous IID Chen noise-seed rule
unchanged, including common noise across sample-size settings. No reseeding,
replacement fits, PSD repair, prediction clipping or success-only mean.
Any incomplete cell receives N/A and its successful/attempted count.

Reuse the 100 already audited C4 fits for p6, total n60000, epsilon1 from
`chen_sprobes_comparison_c4_c5_20261106`. Verify the source protocol, config,
noise seeds, dataset fingerprints, predictions and metrics before reuse.
All other 17 cells require 1,700 new fixed production fits. The p3/n6000
earlier C sweep did not include C4 and is not substituted for these runs.

Freeze this script, its tests, this design, batch script, dependencies and reused
raw records before production. New raw records include full numerical witnesses;
reuse records identify their unchanged prior source. Eighteen separate real-shape
preflights are not production samples. Independent numerical verification uses
the frozen SciPy reconstruction for every successful and failed production
outcome, exact saved prediction hashes and direct test-MSE recalculation.
Export all 18 cells, counts, MSE and separate RMSE aggregations, then recheck
the exports byte for byte. Manuscript edits and current user changes are not
part of the frozen science manifest and must be audited separately.

Execution uses an independent Slurm CPU job and a job-owned named tmux session.
No unrelated job, completed study, source, raw result or reference draft is
modified. A failed batch or missing output is not completion.