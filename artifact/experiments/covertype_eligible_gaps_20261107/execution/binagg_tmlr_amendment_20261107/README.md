# Non-BinAgg Scope Amendment

The user explicitly requested TMLR BinAgg results instead of new BinAgg runs
on 2026-11-07. The original mixed-method job 678157 was cancelled during
production; queued validation job 679115 was cancelled before starting.
Neither job is declared completed. Original scientific inputs, protocol,
logs and all 2453 saved outcomes are retained, including 571 BinAgg outcomes
that are excluded from manuscript integration and further replay.

This separate adapter excludes BinAgg from enumeration and rejects any
attempt to execute or replay it. It retains the original 20 other settings,
2000 fixed seeds and methods without changing the frozen study. At cancellation,
1882 selected attempts were saved; only the 118 missing AdaSSP/naive attempts
at p20/epsilon10 are resumed. No saved attempt is replaced or reseeded.
Every existing raw hash and all amendment inputs are pinned before resuming.

The final selected-results receipt requires exact non-BinAgg replay,
independent metric checks, 600 independent naive solves and 800 independent
Ada-PROBES/AdaSSP algebra checks. Timeouts remain distinct resource exclusions.
Both mean per-fit RMSE and sqrt(mean test MSE) are exported.

TMLR's `tab:covertype_ntrain` reports mean test RMSE for 100k training records
at epsilon10: p8=182.81, p15=161.55, p20=150.60. These are source imports,
not the new study's sqrt(mean MSE) values. The reconstructed reference does
not supply the same dimensions at epsilon1; those entries remain dashed.
Existing manuscript BinAgg entries are not overwritten by another TMLR panel.
The source is reconstructed and not certified byte-exact to the attachment.