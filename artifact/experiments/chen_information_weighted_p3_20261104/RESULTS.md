# Chen Information-Weighted Regression: p=3

n_total=30,000; train=24,000; test=6,000; 100 paired data repeats.
Test MSE multiplied by 1,000, mean +/- sample SD; lower is better.

| Method | Successful repeats | Mean +/- sample SD | Origin |
| --- | ---: | ---: | --- |
| OLS | 100/100 | 0.898907 +/- 0.016992 | new |
| Chen-composed-eps1 | 100/100 | 1.310228 +/- 0.248039 | new |
| Chen-literal-alpha1 | 100/100 | 1.152855 +/- 0.114060 | new |
| Ada-PROBES | 100/100 | 0.899301 +/- 0.016939 | archived Table5 replication |
| AdaSSP | 100/100 | 0.990537 +/- 0.080966 | archived Table5 replication |
| DiffPrivLib | 100/100 | 0.904816 +/- 0.019025 | archived Table5 replication |
| BinAgg | 100/100 | 0.999122 +/- 0.088707 | archived Table5 replication |

## Interpretation Limits

- Chen-composed-eps1 uses conservative (1, 1/24000^2)-DP replace-one accounting with alpha/2 in each final channel.
- Chen-literal-alpha1 uses the printed alpha=1 channels; direct sequential composition gives only (2, 1/24000^2)-DP, not a pure epsilon=1 comparator.
- This is a fixed C=1 implementation of Algorithms 4--5, not author code, a published-table replication, or a certified instantiation of the unspecified sufficiently large theorem constant.
- Gamma and lambda were fixed before results. These outcomes do not establish the method's best tuned performance.
- Baselines use the archived original Table 5 replication and are not newly rerun. DiffPrivLib is the supplied modified wrapper. S-PROBES was not run at p=3.
- Same data, metric and nominal epsilon do not imply matching pure/approximate privacy or adjacency. No equal-privacy dominance is claimed.
- All raw repeats and numerical witnesses are research artifacts, not jointly private releases. Existing manuscript and benchmark artifacts were not edited.

Settings and equations: [DESIGN.md](DESIGN.md). Fixed parameters and source hashes: [protocol.json](protocol.json).
Independent all-repeat replay: [audit.json](audit.json). Machine-readable means: [summary.csv](summary.csv).
