# Fixed C Sweep, 2026-11-06

Exploratory C values: 1,2,4,8,16,32,64,128,256. All six real datasets,
p=1..6, nominal per-attempt epsilon 1 and 10; 100 attempts for every C.
Shared fixed original seed stream across C and epsilon. C multiplies only
Appendix F.3 gamma; sigma, lambda, data and preprocessing stay unchanged.
The original audited first 100 attempts are reused for C=1 without rerunning.

Selection is PER (dataset,p,epsilon): require 100/100 successful fits,
then smallest mean test RMSE; equal means break toward smaller C. Cells
without an eligible C are reported N/A, never imputed from successful fits.
All failure counts and stages retained; no PSD repair, retry or reseeding.
Outputs are compact and isolated under /scratch/shsivaba/chen_c_sweep_20261106.
The frozen previous experiment and its large retry journal are read-only.

This TEST-selected C is exploratory and optimistically biased. It is not a
preselected baseline or a valid held-out estimate of tuning performance.
Neither the unspecified sufficient constant nor end-to-end privacy of
train-derived preprocessing is certified. Epsilon10 is an analytic Gaussian
extension beyond the paper's stated range. No manuscript changes.