# Eligible Covertype Table 7 Gaps

Explicit user authorization: execute missing results only where the existing
algorithm is eligible, and present Table 7 as an image with epsilon columns.
This study does not change any completed experiment or baseline transcription.

- Population: pinned archived D6 snapshot, 100000 training and 25000 test
  records. Seed-42 split, training-only top-p correlation selection and affine
  normalization; original elevation units, unclipped test predictions.
- Dimensions and budgets: p=8,15,20; epsilon=1,10. Ada-PROBES runs only p=8.
  The existing full tensor is excluded at p>=12 for resource reasons, not a
  claim that the mathematical mechanism cannot be defined there. Supplied
  S-PROBES has no p1..5 designs; those omissions are preserved.
- Polynomial-size methods: supplied corrected DiffPrivLib, supplied BinAgg,
  supplied AdaSSP, and the existing revision spectral-regularized equal-budget
  scalar Laplace mechanism. All reuse their owning implementations unchanged.
- 26 settings, exactly 100 fixed attempts each, 2600 new production fits.
  Preflight repeat zero is an uncounted dry run, not a replacement outcome.
- Seeds: parent naive SeedSequence([219,42,p,int(epsilon*100),repeat,4]);
  extension method_seed(base,method) for other baselines. No adaptive search,
  tuning, replacement, cherry-picking, interpolation or incompatible reuse.
- Report sqrt(mean test MSE) over successful fixed attempts, matching the
  existing larger-p convention; also export mean per-fit RMSE and all counts.
  Retain errors, warnings and a predeclared 300-second per-fit timeout.
- Numerical verification: exact seeded fit replays for all 2600 attempts;
  independently recomputed predictions/metrics; independent SciPy reconstruction
  of all 600 regularized scalar solves. This is not a full independently
  implemented BinAgg or objective-perturbation privacy proof.
- Conditional mechanism budgets do not privatize training-derived selection
  or normalization. Raw research witnesses, repeated models and results are
  not a jointly private release. No universal performance claim is made.
- Freeze scientific sources and installed mechanism packages before production.
  Manuscript hashes are recorded separately, permitting authorized presentation
  changes without rewriting numerical provenance or old receipts.