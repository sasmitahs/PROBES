#!/usr/bin/env python3
"""
Covertype training-size sweep (tab:covertype_ntrain).

Subsample Covertype so ~n_train rows land in the train fold after 80/20 split;
evaluate at epsilon=10 for p in {6, 8, 12, 15, 20, 24}.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EVAL_DIR = os.path.expanduser("~/Downloads")
for path in (ROOT, EVAL_DIR):
    if path not in sys.path:
        sys.path.insert(0, path)

import probes_realworld_eval as rw  # noqa: E402

N_TRAIN_GRID = [500, 5_000, 50_000, 100_000]
P_GRID = [6, 8, 12, 15, 20, 24]
EPS = 10.0


def _done_keys(df: pd.DataFrame) -> set[tuple[int, int]]:
    if df.empty:
        return set()
    return {
        (int(r.n_train_target), int(r.p))
        for r in df.drop_duplicates(["n_train_target", "p"]).itertuples()
    }


def _append_checkpoint(out_path: str, df: pd.DataFrame) -> None:
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    header = not os.path.isfile(out_path)
    df.to_csv(out_path, mode="a", header=header, index=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Covertype n_train sweep (tab:covertype_ntrain)")
    parser.add_argument("--iters", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-train", type=int, nargs="+", default=N_TRAIN_GRID)
    parser.add_argument("--p", type=int, nargs="+", default=P_GRID)
    parser.add_argument("--eps", type=float, default=EPS)
    parser.add_argument(
        "--out",
        default=os.path.join(ROOT, "results", "covertype_ntrain.csv"),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Skip (n_train, p) pairs already present in --out",
    )
    args = parser.parse_args()

    models = rw.build_sprobes_models()
    done: set[tuple[int, int]] = set()
    if args.resume and os.path.isfile(args.out):
        done = _done_keys(pd.read_csv(args.out))
        if done:
            print(f"Resuming: skipping {len(done)} completed configs from {args.out}", flush=True)

    _, mc_threads = rw.resolve_parallelism(n_config_jobs=1, n_iters=args.iters)
    t0 = time.time()

    for n_train in args.n_train:
        print(f"\n=== Covertype n_train≈{n_train:,} ===", flush=True)
        X, y, names = rw.load_covertype_elevation(
            n_train=n_train, random_state=args.seed,
        )
        print(f"  loaded n={len(y):,} d={X.shape[1]}", flush=True)

        for p in args.p:
            if p > X.shape[1]:
                print(f"  skip p={p} (> d={X.shape[1]})", flush=True)
                continue
            if (n_train, p) in done:
                print(f"  skip p={p} (already in {args.out})", flush=True)
                continue

            model = models.get(p)
            df, _ = rw.evaluate_sprobes_config(
                X,
                y,
                names,
                p,
                model,
                epsilon=args.eps,
                n_iters=args.iters,
                random_state=args.seed,
                verbose=False,
                n_threads=mc_threads,
                unit_cube_baselines=True,
            )
            df["n_train_target"] = n_train
            df["dataset"] = "Covertype"
            _append_checkpoint(args.out, df)
            done.add((n_train, p))
            print(f"  p={p} eps={args.eps} elapsed={time.time()-t0:.1f}s", flush=True)

    if not os.path.isfile(args.out):
        print("No results written.", flush=True)
        return

    out_df = pd.read_csv(args.out)
    print(f"\nSaved {args.out} ({len(out_df)} rows)")
    pivot = out_df.pivot_table(
        index=["n_train_target", "p"],
        columns="method",
        values="rmse_mean",
        aggfunc="mean",
    )
    print(pivot.round(2))


if __name__ == "__main__":
    main()
