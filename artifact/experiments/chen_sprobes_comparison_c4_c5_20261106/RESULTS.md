# Chen C4/C5 on the S-PROBES Comparison Grid

p=6,8,12,15,20,24; exactly 100 fixed attempts per C and setting.
Comparison entries are RMSE = sqrt(mean test MSE), lower is better.
This is not the mean of per-fit RMSE. That mean and its sample SD are in summary.csv.
No headline metric is given unless all 100 Chen attempts succeed.
There are 8,200 new production fits and 200 unchanged reused archived-D6 p6/epsilon10 fits.

C multiplies the appendix-inspired gamma rule; it is not Algorithm 4 versus Algorithm 5.
Both C settings execute Chen Algorithms 4 and 5 together. No theorem constant is certified.
Epsilon10 uses an analytic Gaussian extension outside the stated alpha<=1 theorem regime.
Privacy is conditional on fixed preprocessing, not end-to-end privacy of feature selection
or empirical normalization. Approximate replace-one and pure add-remove baselines do not
have identical privacy guarantees. No PSD repair, reseeding, retry, or test-based C selection.

Earlier baselines are imported from saved CSVs, not refit. The correlated and archived-D6
CSV values can differ from manuscript transcriptions; these exports use data-matched CSVs.
DiffPrivLib denotes the supplied/modified implementation, not a new stock-library run.
NA means absent/not run in the saved baseline. Naive splitting exists only for IID.

## Correlated synthetic: total n=10000p, fixed dataset per p, split seed 42+p; epsilon=1

| p | OLS | PROBES | Ada-PROBES | S-PROBES | Naive splitting | AdaSSP | DiffPrivLib | BinAgg | Chen C4 | Chen C5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.029977 | NA | 0.030091 | 0.030517 | NA | 0.032232 | 0.445499 | 0.032910 | 0.037850 | 0.040214 |
| 8 | 0.030271 | NA | 0.030791 | 0.031348 | NA | 0.031431 | 114.877590 | 0.032200 | 0.035155 | 0.036709 |
| 12 | 0.030300 | NA | NA | 0.031393 | NA | 0.031493 | 324.029201 | 0.037722 | 0.033945 | 0.035030 |
| 15 | 0.030037 | NA | NA | 0.030984 | NA | 0.031619 | 950.339656 | 0.044624 | 0.034173 | 0.035271 |
| 20 | 0.030108 | NA | NA | 0.031909 | NA | 0.030799 | 2168.672288 | 0.044488 | 0.032536 | 0.033292 |
| 24 | 0.030034 | NA | NA | 0.033187 | NA | 0.031166 | 5882.793229 | 0.047879 | 0.032751 | 0.033447 |

## Correlated synthetic: total n=10000p, fixed dataset per p, split seed 42+p; epsilon=10

| p | OLS | PROBES | Ada-PROBES | S-PROBES | Naive splitting | AdaSSP | DiffPrivLib | BinAgg | Chen C4 | Chen C5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.029977 | NA | 0.029978 | 0.029981 | NA | 0.030015 | 0.029986 | 0.030064 | 0.030399 | 0.030612 |
| 8 | 0.030271 | NA | 0.030290 | 0.030287 | NA | 0.030427 | 0.030295 | 0.030492 | 0.030578 | 0.030707 |
| 12 | 0.030300 | NA | NA | 0.030353 | NA | 0.030409 | 0.270661 | 0.030407 | 0.030539 | 0.030631 |
| 15 | 0.030037 | NA | NA | 0.030119 | NA | 0.030211 | 11.917425 | 0.030604 | 0.030331 | 0.030450 |
| 20 | 0.030108 | NA | NA | 0.030140 | NA | 0.030154 | 2.533421 | 0.031268 | 0.030216 | 0.030266 |
| 24 | 0.030034 | NA | NA | 0.030244 | NA | 0.030244 | 39.717822 | 0.032720 | 0.030254 | 0.030334 |

## IID synthetic: total n=10000p, per-repeat paired data and sequential 80/20 split; epsilon=1

| p | OLS | PROBES | Ada-PROBES | S-PROBES | Naive splitting | AdaSSP | DiffPrivLib | BinAgg | Chen C4 | Chen C5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 0.030009 | 0.030077 | 0.030071 | 0.030173 | 0.031616 | 0.031595 | 0.030350 | 0.031763 | 0.049820 | 0.055880 |
| 8 | 0.030034 | 0.030494 | 0.030494 | 0.030349 | 0.032922 | 0.031672 | 0.030543 | 0.032752 | 0.048413 | 0.054019 |
| 12 | 0.030013 | 0.049588 | 0.046805 | 0.030926 | 0.036701 | 0.031452 | 0.031322 | 0.057848 | 0.047069 | 0.052169 |
| 15 | 0.029989 | NA | NA | 0.030752 | 0.041695 | 0.031754 | 0.032263 | 0.080114 | 0.046559 | 0.051399 |
| 20 | 0.029997 | NA | NA | 0.031339 | 0.050630 | 0.032301 | 0.034364 | 0.102270 | 0.046158 | 0.050668 |
| 24 | 0.029991 | NA | NA | 0.032228 | 0.063997 | 0.032752 | 0.037312 | 0.096533 | 0.045779 | 0.050075 |

## D6 archived-size: 100000 training / 25000 test, fixed seed-42 split; epsilon=10

| p | OLS | PROBES | Ada-PROBES | S-PROBES | Naive splitting | AdaSSP | DiffPrivLib | BinAgg | Chen C4 | Chen C5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 187.495616 | NA | 187.495471 | 187.496647 | NA | 187.510733 | 187.499264 | 187.529060 | 188.022384 | 188.284116 |
| 8 | 182.753060 | NA | 182.762373 | 182.756087 | NA | 182.792291 | 182.770543 | 182.800620 | 183.966673 | 184.495175 |
| 12 | 171.574998 | NA | NA | 171.628362 | NA | 171.969703 | 171.807064 | 172.195483 | 175.394926 | 176.792965 |
| 15 | 161.073904 | NA | NA | 161.163488 | NA | 162.113838 | 161.877019 | 161.541854 | 167.762955 | 169.953974 |
| 20 | 149.679487 | NA | NA | 150.011391 | NA | 153.150333 | 153.685091 | 150.626619 | 160.898649 | 164.308949 |
| 24 | 141.179723 | NA | NA | 142.081891 | NA | 147.947621 | 154721.019689 | 143.063325 | 156.921214 | 161.457851 |

## D6 full: 464809 training / 116203 test, fixed seed-42 split; epsilon=0.5

| p | OLS | PROBES | Ada-PROBES | S-PROBES | Naive splitting | AdaSSP | DiffPrivLib | BinAgg | Chen C4 | Chen C5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 186.897827 | NA | NA | NA | NA | NA | NA | NA | 190.636487 | 192.373185 |
| 8 | 182.241421 | NA | NA | 182.321553 | NA | NA | NA | NA | 189.120404 | 191.942299 |
| 12 | 171.146940 | NA | NA | NA | NA | NA | NA | NA | 188.039420 | 192.878156 |
| 15 | 161.085007 | NA | NA | 162.613227 | NA | NA | NA | NA | 186.651044 | 192.743992 |
| 20 | 149.106161 | NA | NA | 154.915273 | NA | NA | NA | NA | 190.366136 | 199.217181 |
| 24 | 141.738892 | NA | NA | NA | NA | NA | NA | NA | 193.999092 | 204.404997 |

## D6 full: 464809 training / 116203 test, fixed seed-42 split; epsilon=1

| p | OLS | PROBES | Ada-PROBES | S-PROBES | Naive splitting | AdaSSP | DiffPrivLib | BinAgg | Chen C4 | Chen C5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 186.897827 | NA | NA | NA | NA | NA | NA | NA | 188.008570 | 188.562321 |
| 8 | 182.241421 | NA | NA | 182.261875 | NA | NA | NA | NA | 184.505025 | 185.535351 |
| 12 | 171.146940 | NA | NA | NA | NA | NA | NA | NA | 178.274950 | 180.705218 |
| 15 | 161.085007 | NA | NA | 161.488568 | NA | NA | NA | NA | 173.157194 | 176.643788 |
| 20 | 149.106161 | NA | NA | 150.489484 | NA | NA | NA | NA | 169.763097 | 175.153553 |
| 24 | 141.738892 | NA | NA | NA | NA | NA | NA | NA | 168.856677 | 175.527095 |

## D6 full: 464809 training / 116203 test, fixed seed-42 split; epsilon=10

| p | OLS | PROBES | Ada-PROBES | S-PROBES | Naive splitting | AdaSSP | DiffPrivLib | BinAgg | Chen C4 | Chen C5 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 6 | 186.897827 | NA | NA | NA | NA | NA | NA | NA | 186.991248 | 187.012023 |
| 8 | 182.241421 | NA | NA | 182.241666 | NA | NA | NA | NA | 182.410211 | 182.448999 |
| 12 | 171.146940 | NA | NA | NA | NA | NA | NA | NA | 171.623154 | 171.774597 |
| 15 | 161.085007 | NA | NA | 161.088559 | NA | NA | NA | NA | 161.902432 | 162.193148 |
| 20 | 149.106161 | NA | NA | 149.121139 | NA | NA | NA | NA | 150.584494 | 151.146344 |
| 24 | 141.738892 | NA | NA | NA | NA | NA | NA | NA | 143.692176 | 144.471363 |

## Completion and Sources

Successful independently replayed Chen fits: 8400.
Reproduced Chen failures: 0.
Scientific failures are completed outcomes, not omitted or unfinished attempts.

IID/full-D6 baseline CSV: /home/shsivaba/projects_dpmacadam/copilot/results/probes_baseline_replication_20261103/extension/consolidated_report_20261103/summary.csv
Correlated baseline CSV: /home/shsivaba/projects_dpmacadam/2026-07-27_probes/results/correlated_synthetic_paper_format.csv
Archived-size D6 baseline CSV: /home/shsivaba/projects_dpmacadam/2026-07-27_probes/results/probes_realworld_large_datasets.csv

See [summary.csv](summary.csv), [comparisons.csv](comparisons.csv),
[audit.json](audit.json), [protocol.json](protocol.json), and [DESIGN.md](DESIGN.md).
