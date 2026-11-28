# Chen C4: Retained IID Table

p=1..6; total n=2000p,5000p,10000p; epsilon=1; 100 fixed attempts/cell.
Mean per-fit test MSE times 1000, not RMSE. Existing baseline cells are not refit.
C4 remains exploratory and unranked. No replacement or PSD repair.

| p | n=2000p | n=5000p | n=10000p |
| ---: | ---: | ---: | ---: |
| 1 | 52.553 | 20.587 | 9.051 |
| 2 | 27.709 | 9.707 | 4.219 |
| 3 | 21.002 | 7.234 | 3.207 |
| 4 | 17.799 | 6.136 | 2.792 |
| 5 | 15.980 | 5.571 | 2.595 |
| 6 | 14.930 | 5.276 | 2.482 |

1,700 new production fits plus 100 unchanged reused IID p6/n60000 fits.
Every outcome, dataset fingerprint and split is checked; numerical replay uses
the frozen independent SciPy verifier. Failed attempts remain in raw records.
The supplied public [0,1] data recipe is used without an additional train-min/max
transformation, matching the supplied IID runner rather than refitting baselines.
Chen uses approximate replace-one privacy with delta=min(1e-6,n_train^-2);
PROBES uses pure add/remove privacy. Fixed research seeds/witnesses are not DP releases.
C4 does not certify unspecified theorem constants or a held-out tuning rule.

See [DESIGN.md](DESIGN.md), [summary.csv](summary.csv), [audit.json](audit.json)
and [protocol.json](protocol.json).
