# Fixed C=4 versus C=5 comparison, 2026-11-06

The six original real-data snapshots and preprocessing, p=1..6, epsilon=1 and
10, and 100 fixed seeds per cell are unchanged. The earlier audited C sweep's
72 C=4 cells are reused read-only, with their raw hashes and summaries checked
against its audit. Only 72 C=5 cells (7200 attempts) are newly fit on scratch.
C multiplies Appendix F.3 gamma only. No repair, retries, or reseeding.

Only 100/100-success cells are eligible; the lower mean test RMSE wins, ties
going to C=4. Partial-success means are not used. Replay all new attempts and
check all reused C=4 hashes before exporting comparisons. Selecting on test
RMSE is exploratory and optimistically biased. Preprocessing is not end-to-end
private. Epsilon=10 extends beyond the paper's stated alpha<=1 regime. Neither
C certifies the paper's unspecified sufficient constant. No manuscript changes.