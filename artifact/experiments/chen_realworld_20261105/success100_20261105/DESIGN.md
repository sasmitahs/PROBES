# C=1: First 100 Successful Fits

User-requested continuation of all 72 C=1 cells: D1-D6, p=1..6,
nominal single-attempt epsilon=1,10. Include the original attempts 0..99;
continue the same deterministic seed stream from attempt 100 until exactly
100 successes per cell. Do not select by RMSE, replace failures, change
gamma, repair matrices, clip predictions, or rerun successful fits.

The original frozen protocol and outputs are read-only. New attempts retain
all success and failure witnesses in compressed chunks, with resumable
deterministic indices, checksums, and a separate protocol. Each worker stops
immediately at its 100th success. A 2 GiB storage reserve and scheduler time
limit may interrupt execution; unfinished cells are incomplete, not averaged
as if finished. There is no statistical retry cap.

The estimand is test RMSE CONDITIONAL ON THE FIT SUCCEEDING, averaged over
the first 100 successes. Report sample SD, total attempts, failure counts,
failure stages and empirical success rate. This does not replace the original
100-attempt failure-inclusive benchmark or establish unconditional utility.

Nominal epsilon labels identify the single-attempt calibration only. Repeating
private queries until success is NOT certified at the same end-to-end privacy
budget; neither composition nor rejection conditioning is accounted for here.
Train-derived preprocessing is also not privatized. Seeds and full witnesses
are research artifacts, not private releases. Neither gamma rule certifies
unspecified theorem constants. No manuscript changes are authorized.