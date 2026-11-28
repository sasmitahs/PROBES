"""List or execute a complete paper-sized grid, sequentially and without overwrites."""

import argparse
from itertools import product
import json
from pathlib import Path
import shlex
import subprocess
import sys

from runtime import ROOT


def commands(table, output):
    regular = ["OLS", "Ada-P", "AdaSSP", "DPrivLib", "BinAgg", "Chen"]
    high = ["OLS", "Ada-P", "S-P", "DPrivLib", "BinAgg", "AdaSSP", "Chen", "Naive-L", "Naive-G"]
    if table == "realworld":
        cases = product(("D1", "D2", "D3", "D4", "D5"), range(1, 7), (.5, 1., 10.), (10000,))
    elif table == "iid-low":
        cases = product(("iid",), range(1, 7), (1.,), (2000, 5000, 10000))
    elif table == "iid-high":
        cases = product(("iid",), (6, 8, 12, 15, 20, 24), (1.,), (10000,))
    elif table == "covertype":
        cases = product(("D6",), (1, 2, 3, 4, 5, 6, 8, 12, 15, 20, 24), (1., 10.), (10000,))
    else:
        cases = product(("correlated",), (4, 5, 6, 8, 12, 15, 20, 24), (1., 10.), (10000,))
    for dataset, p, epsilon, multiplier in cases:
        methods = list(regular if table in ("realworld", "iid-low") else high)
        if p >= 12 and "Ada-P" in methods:
            methods.remove("Ada-P")
        if p not in (6, 8, 12, 15, 20, 24) and "S-P" in methods:
            methods.remove("S-P")
        cell = f"{dataset}-p{p}-e{epsilon:g}-m{multiplier}"
        yield [sys.executable, "-B", str(ROOT / "reproduce.py"), "--dataset", dataset,
               "--p", str(p), "--epsilon", str(epsilon), "--multiplier", str(multiplier),
               "--repeats", "100", "--methods", *methods, "--output", str(output / cell)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", required=True, choices=("realworld", "iid-low", "iid-high", "covertype", "correlated"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute", action="store_true", help="Actually execute all 100-repeat cells")
    args = parser.parse_args()
    args.output = args.output.resolve()
    grid = list(commands(args.table, args.output))
    if args.execute:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "plan.json").write_text(json.dumps(grid, indent=2) + "\n")
    for command in grid:
        print(shlex.join(command), flush=True)
        if args.execute:
            subprocess.run(command, check=True, cwd=ROOT)
    print(f"{len(grid)} cells; fresh validation seeds, not claimed identical to historical noise.")


if __name__ == "__main__":
    main()
