# Fixed Real-Data Chen Comparison

Scope requested: D1-D6, p=1..6, epsilon=1 and10, 100 noise repeats/cell.
Two fixed gamma rules retained from prior preparation: appendix_c1 and
theorem_leading. Thus144cells/14400attempts. Do not select or tune by results.
The saved engine defines both rules exactly. K4,lambda1/sqrt(ntrain),
beta=min(1e-6,1/ntrain^2),confidence.05,B=sqrt(p+1),intercept included.
The printed Gaussian formula is preserved at epsilon1. At epsilon10 use
max(printed sigma, analytically sufficient sigma) for joint normalized
sensitivity sqrt8 and target delta=beta/2; this is a labeled extension
beyond the paper's stated alpha<=1 range, not verbatim author code.

Data are official California/NYCJan2022/Appliances/Superconductivity/MSD/
Covertype. Snapshot preparation follows supplied loaders, fixed caps and
seed42; training targets16512,1000,15788,17010,50000,100000 respectively.
Train-only correlation selection and minmax normalization match supplied
code. Test predictions use original units without clipping out-of-range
test covariates or predictions. Normalized training inputs are bounded.
Training-derived preprocessing is NOT privately accounted: privacy claims
are conditional on fixed preprocessing only. Do not claim end-to-end DP.
The currently supplied loaders produce25/53predictors for Appliances/
Covertype versus manuscript26/54. Preserve exclusion of random columns
and classification labels; document OLS differences, never force a match.
The Taxi seed0 exploratory snapshot is preserved, seed42 matches Table4.

First half=floor(n/2); Algorithm4 uses four floor(firsthalf/4) disjoint
batches, dropping only its remainder as printed floor-batch convention.
Second half uses ALL remaining rows and actual mean sensitivity1/len(D1).
No PSD flooring or reseeding; retain first invalid spectral matrix witnesses
and failure stage. Means/SD are N/A unless all100repeats succeed. This
failure policy is research reporting, not a fully specified DP failure
release mechanism. Seeds/witnesses/failures are not DP public outputs.

Register source/environment/snapshot hashes before production. Workers own
distinctcells, parent holds exclusive lock, results atomic and checked on
resume. Independent verifier rebuilds all noise, moments, spectral updates,
coefficients, predictions and original-unitRMSE for every successfulrun;
reproduces all spectralfailures. IndependentGaussian delta check percell.
Data snapshots/preprocessing receipts and OLS comparisons pinned. No change
to manuscript/olderexperiments. Neither gamma has certified hiddenconstants.