# Missing Option A Cells

Explicitly authorized by the user on 2026-11-07. Run only Chen Algorithms
4 and 5, appendix-inspired gamma multiplied by fixed C=4, epsilon=0.5,
D1-D5, p=1..6. There are 30 settings and 100 fixed attempts per setting.
No C sweep, retries until success, PSD repair, or baseline refits.

Reuse the registered parent engine, local data snapshots, seed-42 split,
train-only Pearson feature selection, normalization and original-unit
test prediction. Fit seeds exactly match the previous epsilon=1/10 study.
Delta=min(1e-6,n_train^-2); calibrate epsilon=0.5 using the parent function.
Freeze source hashes and all configurations before execution. Store raw
outcomes in isolated scratch storage, with checksums and prediction hashes.
Replay all attempts twice through the same engine and validate exports.
This verifies reproducibility, not an independent algorithm implementation.

Only report mean RMSE and sample SD for 100/100 successful fits; otherwise
retain failure counts and mark the cell unavailable. Previously test-selected
C=4 remains exploratory and does not certify unknown theorem constants.
Train-derived preprocessing is not end-to-end private. Approximate replace-one
privacy is not identical to PROBES pure add/remove privacy. Raw seeded
witnesses are research artifacts, not private releases. Preserve prior studies
and manuscript content; the selected preview can consume the verified export.