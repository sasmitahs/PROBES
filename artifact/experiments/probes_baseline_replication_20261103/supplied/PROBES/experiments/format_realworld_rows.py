#!/usr/bin/env python3
"""Format real-world benchmark rows for tmlr1.tex from CSV results."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

PRIVATE_METHODS = ["Ada-PROBES", "S-PROBES", "AdaSSP", "DiffPrivLib", "BinAgg"]
EPSILONS = [0.5, 1.0, 10.0]
SHORT = {
    "Ada-PROBES": "Ada-P",
    "S-PROBES": "S-P",
    "AdaSSP": "AdaSSP",
    "DiffPrivLib": "DPrivLib",
    "BinAgg": "BinAgg",
}


def fmt_rmse(val: float | None) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "{---}"
    val = float(val)
    if val >= 1e4:
        exp = int(math.floor(math.log10(abs(val))))
        mant = val / (10 ** exp)
        if abs(mant - round(mant)) < 0.05:
            mant_s = f"{int(round(mant))}"
        elif abs(mant * 10 - round(mant * 10)) < 0.05:
            mant_s = f"{mant:.1f}"
        else:
            mant_s = f"{mant:.2f}"
        return f"${mant_s}{{\\times}}10^{{{exp}}}$"
    if abs(val - round(val, 2)) < 1e-9:
        return f"{val:.2f}".rstrip("0").rstrip(".") if "." in f"{val:.2f}" else f"{val:.2f}"
    return f"{val:.3f}".rstrip("0").rstrip(".")


def rank_private(vals: dict[str, float | None]) -> dict[str, str]:
    finite = {k: v for k, v in vals.items() if v is not None and np.isfinite(v)}
    out = {k: fmt_rmse(vals.get(k)) for k in PRIVATE_METHODS}
    if not finite:
        return out
    sorted_items = sorted(finite.items(), key=lambda kv: kv[1])
    best_m, second_m = sorted_items[0][0], sorted_items[1][0] if len(sorted_items) > 1 else None
    out[best_m] = f"\\best{{{fmt_rmse(finite[best_m]).lstrip('$').rstrip('$') if finite[best_m] >= 1e4 else fmt_rmse(finite[best_m])}}}"
    # fix best for sci notation
    best_raw = fmt_rmse(finite[best_m])
    if best_raw.startswith("$"):
        out[best_m] = f"\\best{{{best_raw[1:-1]}}}" if "times" in best_raw else f"\\best{{{finite[best_m]:.3f}".rstrip("0").rstrip(".") + "}"
    else:
        out[best_m] = f"\\best{{{best_raw}}}"
    if second_m is not None and finite[second_m] != finite[best_m]:
        second_raw = fmt_rmse(finite[second_m])
        if second_raw.startswith("$"):
            out[second_m] = f"\\second{{{second_raw[1:-1]}}}"
        else:
            out[second_m] = f"\\second{{{second_raw}}}"
    return out


def load_unit_cube(csv_path: Path, dataset: str, p: int) -> dict:
    df = pd.read_csv(csv_path)
    if "protocol" in df.columns:
        df = df[df["protocol"] == "unit_cube"]
    sub = df[(df["dataset"] == dataset) & (df["p"] == p)]
    if sub.empty:
        raise KeyError(f"No rows for {dataset} p={p} in {csv_path}")
    ols = float(sub[sub["method"] == "OLS"]["ols_rmse"].iloc[0])
    by_eps: dict[float, dict[str, float | None]] = {}
    for eps in EPSILONS:
        row = sub[sub["epsilon"] == eps]
        vals: dict[str, float | None] = {}
        for m in PRIVATE_METHODS:
            mrow = row[row["method"] == m]
            if mrow.empty or int(mrow["n_valid"].iloc[0]) == 0:
                vals[m] = None
            else:
                vals[m] = float(mrow["rmse_mean"].iloc[0])
        by_eps[eps] = vals
    return {"ols": ols, "by_eps": by_eps}


def format_row(p: int, data: dict) -> str:
    lines = [f" & {p} & {fmt_rmse(data['ols'])}"]
    for eps in EPSILONS:
        ranked = rank_private(data["by_eps"][eps])
        cells = " & ".join(ranked[m] for m in PRIVATE_METHODS)
        lines.append(f"   & {cells}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", nargs="+", required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--p", type=int, nargs="+", default=[15, 20])
    args = parser.parse_args()

    merged: dict[int, dict] = {}
    for csv in args.csv:
        path = Path(csv)
        for p in args.p:
            try:
                merged[p] = load_unit_cube(path, args.dataset, p)
            except KeyError as exc:
                print(f"# skip: {exc}")

    for p in args.p:
        if p not in merged:
            continue
        print(f"% {args.dataset} p={p}")
        print(format_row(p, merged[p]))
        print()


if __name__ == "__main__":
    main()
