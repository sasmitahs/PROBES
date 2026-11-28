# Initial Replication Results

Setup and initial checks completed. Full paper replication is NOT complete.

- Upstream tests: BinAgg {'passed': 99, 'skipped': 10, 'failed': 0}; DiffPrivLib regression {'passed': 13, 'skipped': 0, 'failed': 0}.
- Both seeded BinAgg example executions agree exactly. Stock DiffPrivLib was tested without the supplied monkeypatch.
- Official MATLAB AdaSSP subset: 300 fold results; its non-private reference is unit ridge, not plain OLS.
- BinAgg paper-setting attempt: 2,000 repetitions, 10,000 valid coefficient intervals; coverages [0.956, 0.9535, 0.9605, 0.959, 0.9535]. Near-nominal coverage, not exact Table 1 agreement; standard deviations differ.
- IBM official tutorial: all 100 epsilon scores executed and saved, including extreme negative R2 values; no exact upstream numerical target is available.
- Supplied i.i.d. completed dimensions: [1, 2, 3, 4, 5, 6, 8].
- Supplied benchmark: 10500 rows, 9000 finite fits, 1500 expected not-applicable rows; no unexpected missing values.
- Archived printed values matched in 35/90 cells; maximum relative discrepancy 7.0260%.
- No new manuscript values were installed and no existing table was edited.

| p | total n | supplied method | archived MSE | reproduced MSE | difference (%) |
|---:|---:|---|---:|---:|---:|
| 1 | 2000 | Ada-PROBES | 0.000911 | 0.000910847591 | -0.0167 |
| 1 | 2000 | AdaSSP | 0.00421 | 0.00420768091 | -0.0551 |
| 1 | 2000 | DiffPrivLib | 0.001 | 0.00100089355 | +0.0894 |
| 1 | 2000 | BinAgg | 0.00196 | 0.00195524785 | -0.2425 |
| 1 | 5000 | Ada-PROBES | 0.000897 | 0.000896921929 | -0.0087 |
| 1 | 5000 | AdaSSP | 0.00135 | 0.00135483951 | +0.3585 |
| 1 | 5000 | DiffPrivLib | 0.000913 | 0.000906663989 | -0.6940 |
| 1 | 5000 | BinAgg | 0.00128 | 0.00128111034 | +0.0867 |
| 1 | 10000 | Ada-PROBES | 0.000906 | 0.000906249515 | +0.0275 |
| 1 | 10000 | AdaSSP | 0.00103 | 0.00102650989 | -0.3388 |
| 1 | 10000 | DiffPrivLib | 0.00091 | 0.000909844661 | -0.0171 |
| 1 | 10000 | BinAgg | 0.00108 | 0.00107752467 | -0.2292 |
| 2 | 4000 | Ada-PROBES | 0.000902 | 0.000902326835 | +0.0362 |
| 2 | 4000 | AdaSSP | 0.00254 | 0.00253531673 | -0.1844 |
| 2 | 4000 | DiffPrivLib | 0.00102 | 0.0010023184 | -1.7335 |
| 2 | 4000 | BinAgg | 0.00184 | 0.00183891451 | -0.0590 |
| 2 | 10000 | Ada-PROBES | 0.000907 | 0.000907126787 | +0.0140 |
| 2 | 10000 | AdaSSP | 0.00136 | 0.00135870428 | -0.0953 |
| 2 | 10000 | DiffPrivLib | 0.000922 | 0.000922530321 | +0.0575 |
| 2 | 10000 | BinAgg | 0.00119 | 0.00118992472 | -0.0063 |
| 2 | 20000 | Ada-PROBES | 0.0009 | 0.000899586811 | -0.0459 |
| 2 | 20000 | AdaSSP | 0.000987 | 0.000987070667 | +0.0072 |
| 2 | 20000 | DiffPrivLib | 0.000904 | 0.00090234463 | -0.1831 |
| 2 | 20000 | BinAgg | 0.00102 | 0.00101986419 | -0.0133 |
| 3 | 6000 | Ada-PROBES | 0.000909 | 0.000909469157 | +0.0516 |
| 3 | 6000 | AdaSSP | 0.00188 | 0.00188177486 | +0.0944 |
| 3 | 6000 | DiffPrivLib | 0.00107 | 0.00102467011 | -4.2364 |
| 3 | 6000 | BinAgg | 0.00184 | 0.00184131488 | +0.0715 |
| 3 | 15000 | Ada-PROBES | 0.000905 | 0.000904620489 | -0.0419 |
| 3 | 15000 | AdaSSP | 0.00124 | 0.00124282248 | +0.2276 |
| 3 | 15000 | DiffPrivLib | 0.000925 | 0.000932045685 | +0.7617 |
| 3 | 15000 | BinAgg | 0.00117 | 0.00116515465 | -0.4141 |
| 3 | 30000 | Ada-PROBES | 0.000899 | 0.0008993015 | +0.0335 |
| 3 | 30000 | AdaSSP | 0.000991 | 0.000990537275 | -0.0467 |
| 3 | 30000 | DiffPrivLib | 0.000905 | 0.000904816002 | -0.0203 |
| 3 | 30000 | BinAgg | 0.000999 | 0.000999122042 | +0.0122 |
| 4 | 8000 | Ada-PROBES | 0.000919 | 0.000918881246 | -0.0129 |
| 4 | 8000 | AdaSSP | 0.00177 | 0.00177088915 | +0.0502 |
| 4 | 8000 | DiffPrivLib | 0.00112 | 0.00119869156 | +7.0260 |
| 4 | 8000 | BinAgg | 0.00159 | 0.00158508477 | -0.3091 |
| 4 | 20000 | Ada-PROBES | 0.0009 | 0.000899695812 | -0.0338 |
| 4 | 20000 | AdaSSP | 0.00121 | 0.00121245399 | +0.2028 |
| 4 | 20000 | DiffPrivLib | 0.00093 | 0.000926310598 | -0.3967 |
| 4 | 20000 | BinAgg | 0.00122 | 0.00122256412 | +0.2102 |
| 4 | 40000 | Ada-PROBES | 0.000901 | 0.000901116727 | +0.0130 |
| 4 | 40000 | AdaSSP | 0.000989 | 0.000988977018 | -0.0023 |
| 4 | 40000 | DiffPrivLib | 0.00091 | 0.000910751613 | +0.0826 |
| 4 | 40000 | BinAgg | 0.00105 | 0.00104735766 | -0.2517 |
| 5 | 10000 | Ada-PROBES | 0.000946 | 0.000945600287 | -0.0423 |
| 5 | 10000 | AdaSSP | 0.00168 | 0.0016802609 | +0.0155 |
| 5 | 10000 | DiffPrivLib | 0.00125 | 0.00126083849 | +0.8671 |
| 5 | 10000 | BinAgg | 0.00189 | 0.00188521141 | -0.2534 |
| 5 | 25000 | Ada-PROBES | 0.000905 | 0.000905224407 | +0.0248 |
| 5 | 25000 | AdaSSP | 0.00118 | 0.00118000559 | +0.0005 |
| 5 | 25000 | DiffPrivLib | 0.000957 | 0.000957856789 | +0.0895 |
| 5 | 25000 | BinAgg | 0.00121 | 0.00120533912 | -0.3852 |
| 5 | 50000 | Ada-PROBES | 0.000905 | 0.000904863669 | -0.0151 |
| 5 | 50000 | AdaSSP | 0.000996 | 0.000995655469 | -0.0346 |
| 5 | 50000 | DiffPrivLib | 0.000918 | 0.000916394373 | -0.1749 |
| 5 | 50000 | BinAgg | 0.00104 | 0.00104384044 | +0.3693 |
| 6 | 12000 | Ada-PROBES | 0.001 | 0.00100197669 | +0.1977 |
| 6 | 12000 | S-PROBES | 0.00114 | 0.00113708855 | -0.2554 |
| 6 | 12000 | AdaSSP | 0.00161 | 0.00160534178 | -0.2893 |
| 6 | 12000 | DiffPrivLib | 0.00133 | 0.00135550442 | +1.9176 |
| 6 | 12000 | BinAgg | 0.0021 | 0.00209605766 | -0.1877 |
| 6 | 30000 | Ada-PROBES | 0.000921 | 0.00092083705 | -0.0177 |
| 6 | 30000 | S-PROBES | 0.000939 | 0.000938769475 | -0.0246 |
| 6 | 30000 | AdaSSP | 0.00113 | 0.00113381393 | +0.3375 |
| 6 | 30000 | DiffPrivLib | 0.000977 | 0.000970854084 | -0.6291 |
| 6 | 30000 | BinAgg | 0.00118 | 0.00118036677 | +0.0311 |
| 6 | 60000 | Ada-PROBES | 0.000905 | 0.000905106473 | +0.0118 |
| 6 | 60000 | S-PROBES | 0.000911 | 0.000911376398 | +0.0413 |
| 6 | 60000 | AdaSSP | 0.001 | 0.00100227885 | +0.2279 |
| 6 | 60000 | DiffPrivLib | 0.000918 | 0.000918952615 | +0.1038 |
| 6 | 60000 | BinAgg | 0.00105 | 0.00105202387 | +0.1927 |
| 8 | 16000 | Ada-PROBES | 0.00151 | 0.00150707242 | -0.1939 |
| 8 | 16000 | S-PROBES | 0.00143 | 0.00143412651 | +0.2886 |
| 8 | 16000 | AdaSSP | 0.00155 | 0.00155074968 | +0.0484 |
| 8 | 16000 | DiffPrivLib | 0.00175 | 0.00167532442 | -4.2672 |
| 8 | 16000 | BinAgg | 0.00453 | 0.00453367344 | +0.0811 |
| 8 | 40000 | Ada-PROBES | 0.000997 | 0.000996932048 | -0.0068 |
| 8 | 40000 | S-PROBES | 0.00097 | 0.000969979525 | -0.0021 |
| 8 | 40000 | AdaSSP | 0.00111 | 0.0011114912 | +0.1343 |
| 8 | 40000 | DiffPrivLib | 0.00101 | 0.00104032593 | +3.0026 |
| 8 | 40000 | BinAgg | 0.00173 | 0.00172708598 | -0.1684 |
| 8 | 80000 | Ada-PROBES | 0.000929 | 0.000928779199 | -0.0238 |
| 8 | 80000 | S-PROBES | 0.000923 | 0.000923174251 | +0.0189 |
| 8 | 80000 | AdaSSP | 0.001 | 0.00100259174 | +0.2592 |
| 8 | 80000 | DiffPrivLib | 0.000933 | 0.000934174514 | +0.1259 |
| 8 | 80000 | BinAgg | 0.00109 | 0.00109085845 | +0.0788 |

## Outstanding

- BinAgg repository supplies examples/tests, not a full paper reproduction driver and numeric targets.
- Ten upstream real-data integration tests skip missing CSV fixtures.
- BinAgg Table 1 reconstruction uses explicit fixed truth/data/noise seeds and fresh data per repetition; these choices are not fully specified by the paper. Coverage is near nominal but standard deviations do not match.
- IBM tutorial uses unseeded private noise and initially infers bounds; the full raw epsilon sweep retains extreme negative R2 values hidden by upstream plot limits.
- AdaSSP run is a seeded five-size subset with the official non-private unit-ridge control, not the full paper grid.
- Supplied benchmark scope is i.i.d. synthetic at epsilon=1, three sample sizes, 100 repeats; completed dimensions are explicitly listed.
- Current upstream dependencies are not an original locked 2026-06-28 environment.
- Supplied DiffPrivLib mutates upstream module globals; official validation was run in another process.
- Fixed seeds and saved raw outputs are research artifacts, not jointly private releases.
