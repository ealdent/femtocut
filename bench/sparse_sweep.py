#!/usr/bin/env python3
"""Training time on sparse synthetic data, femtocut vs LIBLINEAR.

femtocut stores rows dense, so its cost per weight update grows with the
number of features; LIBLINEAR's grows with the number of non-zeros. This
sweep measures how the two compare over a grid of row width and non-zero
share, and how a warm-started femtocut update compares with a full LIBLINEAR
retrain.

Data: count-like values (1 + Poisson(1)) on a Zipf-like choice of features,
max-abs scaled; labels from a sparse linear rule with 3% of them flipped.
Every cell is timed with the benchmark adapters (same timed regions as
run_benchmarks.py) for both losses at C = 1 and C = 16.

  bench/.venv/bin/python -I bench/sparse_sweep.py --cpu 3
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svmbench.impls import Femtocut, FitConfig, Liblinear, Timing  # noqa: E402

LOSSES = ["squared_hinge", "hinge"]
CS = [1.0, 16.0]
UPDATES = 20


def make_data(rows: int, features: int, nnz: int, seed: int):
    rng = np.random.default_rng(seed)
    log_p = -0.8 * np.log(np.arange(1, features + 1))
    X = np.zeros((rows, features))
    for i in range(rows):
        # Gumbel top-k: a weighted sample without replacement.
        cols = np.argpartition(log_p + rng.gumbel(size=features), -nnz)[-nnz:]
        X[i, cols] = rng.poisson(1.0, nnz) + 1.0
    w = np.zeros(features)
    support = rng.choice(features, size=max(features // 20, min(features, 50)), replace=False)
    w[support] = rng.normal(size=support.size)
    s = X @ w
    y = np.where(s > np.median(s), 1, -1).astype(np.int32)
    flip = rng.random(rows) < 0.03
    y[flip] = -y[flip]
    return X, y


def run_cell(rows, test_rows, features, nnz, timing, seed):
    X, y = make_data(rows + test_rows, features, nnz, seed)
    scale = np.abs(X[:rows]).max(axis=0)
    scale[scale == 0] = 1.0
    X /= scale
    Xtr, ytr, Xte = X[:rows], y[:rows], X[rows:]
    fm, ll = Femtocut(), Liblinear()
    try:
        fm.set_data(Xtr, ytr)
        ll.set_data(Xtr, ytr)
        speed, agree, retrain = [], [], {}
        for loss in LOSSES:
            for C in CS:
                cfg = FitConfig(C=C, loss=loss)
                a, b = fm.fit(cfg, timing), ll.fit(cfg, timing)
                speed.append(b.time / a.time)
                agree.append(np.mean(a.predict(Xte) == b.predict(Xte)))
                if C == 1.0:
                    retrain[loss] = b.time
        update = []
        for loss in LOSSES:
            steps, _ = fm.incremental(FitConfig(C=1.0, loss=loss), rows - UPDATES, 1, True)
            update.append(retrain[loss] / np.median([s[0] for s in steps[1:]]))
    finally:
        fm.close()
    geo = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731
    return geo(speed), geo(update), min(agree)


def fmt(speedup: float) -> str:
    r = speedup if speedup >= 1 else 1 / speedup
    word = "faster" if speedup >= 1 else "slower"
    return (f"{r:.1f}" if r < 10 else f"{r:.0f}") + f"× {word}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", type=int, default=2000, help="training rows")
    ap.add_argument("--test-rows", type=int, default=500, help="rows for the prediction-agreement check")
    ap.add_argument("--features", type=int, nargs="*", default=[256, 1024, 4096, 16384])
    ap.add_argument("--shares", type=float, nargs="*", default=[1.0, 0.3, 0.1, 0.03, 0.01, 0.003],
                    help="non-zero share per row")
    ap.add_argument("--min-nnz", type=int, default=4, help="skip cells with fewer non-zeros per row")
    ap.add_argument("--max-nnz", type=int, default=4096, help="skip cells with more non-zeros per row")
    ap.add_argument("--min-seconds", type=float, default=0.2, help="timed runs continue until this much time")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cpu", type=int, help="pin this process and the femtocut worker to one CPU core")
    args = ap.parse_args()
    if args.cpu is not None:
        os.sched_setaffinity(0, {args.cpu})
    timing = Timing(max_reps=5, min_seconds=args.min_seconds)

    results = {}
    for d in args.features:
        for share in args.shares:
            nnz = round(share * d)
            if args.min_nnz <= nnz <= args.max_nnz:
                results[d, share] = (nnz, *run_cell(args.rows, args.test_rows, d, nnz, timing, args.seed))
                print(f"features={d} share={share:g} nnz={nnz}: speed {results[d, share][1]:.3f} "
                      f"update {results[d, share][2]:.3f} agreement {results[d, share][3]:.3f}",
                      file=sys.stderr, flush=True)

    print(f"{args.rows} training rows. Each cell says how femtocut compares with LIBLINEAR.\n")
    for title, k in [("Training time (geometric mean over both losses, C = 1 and 16)", 1),
                     (f"femtocut warm update of one row (median of {UPDATES}) vs a full LIBLINEAR retrain "
                      f"(geometric mean over both losses, C = 1)", 2)]:
        print(f"{title}\n")
        print("| features | " + " | ".join(f"{s * 100:g}% non-zero" for s in args.shares) + " |")
        print("|---:|" + "---:|" * len(args.shares))
        for d in args.features:
            cells = [fmt(results[d, s][k]) if (d, s) in results else "–" for s in args.shares]
            print(f"| {d} | " + " | ".join(cells) + " |")
        print()
    print(f"Lowest test-prediction agreement in any cell: {min(r[3] for r in results.values()):.1%}")


if __name__ == "__main__":
    main()
