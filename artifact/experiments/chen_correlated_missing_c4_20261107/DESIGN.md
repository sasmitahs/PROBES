# Missing Correlated Chen C4 Comparisons

Explicit preceding user authorization requested Chen runs and table additions
for both synthetic comparisons. IID completion is separate and already audited.
Only p=4,5 at epsilon=1,10 need new correlated C4 production fits. The other
twelve historical-row Chen means can be derived from unchanged audited outcomes
in `chen_sprobes_comparison_c4_c5_20261106`; do not rerun them for production.

Total n=10000p, training n=8000p, test n=2000p. Reuse the exact source correlated
generator and normalization from the earlier C4 comparison: fixed per-p data,
seed=42+10000p, split seed=42+p, all features retained, train-only affine
normalization and inverse-target scaling for evaluation. The source uses Z@A
for the Gaussian feature block; the manuscript's Z@A-transpose describes the
same distribution but is not claimed to be a seed-identical implementation.
Training-derived and full-data generation normalization are not end-to-end DP.

Use the unchanged Chen Algorithms 4 and 5 engine with its appendix-inspired
gamma times C4, four spectral epochs, lambda=1/sqrt(n_train), confidence .05,
bound=sqrt(p+1), delta=min(1e-6,n_train^-2), and the earlier noise-seed rule.
C4 remains exploratory and unranked. Epsilon10's analytic Gaussian calibration
extends beyond the stated alpha<=1 theorem regime. No certified unknown theorem
constant or equal pure add/remove guarantee is asserted.

Exactly 100 fixed attempts per each of four new settings: 400 new fits. Preserve
all failed outcomes with no reseeding, replacement, PSD repair, or prediction
clipping. No success-only headline. Historical H cells require mean per-fit
test RMSE, not the export E cells' sqrt(mean test MSE). Save both separately.
Do not refit historical baselines, replace their transcriptions, rerank them,
modify existing E rows or pool the H/E aggregations.

Freeze sources and configuration before production. Check p4/5 OLS against
the source CSV and p6 data/config/noise fingerprint against a prior audited
record. Four real-shape preflights precede production. Replay every new fit
independently with the frozen SciPy verifier; verify saved predictions and
metrics exactly, then byte-check all exports. Run in independent Slurm-owned
named tmux, with persistent logs and an explicit exit status. The manuscript
is edited only after the numerical audit passes and is audited separately.