#!/usr/bin/env python3
"""Paired timing and exact-result comparison of two femtocut builds.

Both executables must speak the protocol of examples/bench_worker.rs. Build
and copy each worker before running: changing either executable during a run
is an error. The committed splits, scaling, C grid, stopping rules and timed
regions are used. Each case runs both workers in alternating order (AB, BA,
...); only one worker trains at a time.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

for _key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_benchmarks as suite
from svmbench import datasets as dsets
from svmbench.impls import Femtocut, FitConfig, Timing

LOSSES = ("squared_hinge", "hinge")
PROTOCOLS = ("cv", "fidelity", "incremental", "scaling")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_digest(model):
    h = hashlib.sha256()
    for a in (model.labels, model.W, model.objectives):
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def exact_models(a, b):
    return all(x.shape == y.shape and x.tobytes() == y.tobytes()
               for x, y in ((a.labels, b.labels), (a.W, b.W), (a.objectives, b.objectives)))


def stats(model):
    return [model.passes, model.converged, model.info]


class Comparison:
    def __init__(self, args):
        self.paths = (args.baseline.resolve(), args.candidate.resolve())
        self.hashes = [digest(p) for p in self.paths]
        self.workers = [Femtocut(p) for p in self.paths]
        self.rounds = args.rounds
        self.raw = gzip.open(args.out / "pairs.jsonl.gz", "wt")
        self.records = []

    def close(self):
        self.raw.close()
        for worker in self.workers:
            worker.close()
        if [digest(p) for p in self.paths] != self.hashes:
            raise RuntimeError("A worker executable changed during the comparison")

    def data(self, X, y):
        for worker in self.workers:
            worker.set_data(X, y)

    def record(self, key, cfg, models, times, same, **extra):
        medians = [float(np.median(t)) for t in times]
        row = {**key, **asdict(cfg), "times": times, "median_seconds": medians,
               "ratio": medians[1] / medians[0], "exact": bool(same),
               "model_sha256": [model_digest(m) for m in models], **extra}
        self.raw.write(json.dumps(row, separators=(",", ":")) + "\n")
        self.raw.flush()
        self.records.append(row)

    def fit(self, key, cfg, timing=Timing(), evaluation=None):
        times = [[], []]
        models = [None, None]
        same = True
        first = None
        for round_id in range(self.rounds):
            for i in (0, 1) if round_id % 2 == 0 else (1, 0):
                m = self.workers[i].fit(cfg, timing)
                times[i].append(m.time)
                models[i] = m
                if first is None:
                    first = m
                same &= exact_models(first, m) and stats(first) == stats(m)
        extra = {}
        if evaluation is not None:
            X, y = evaluation
            predictions = [m.predict(X) for m in models]
            same &= np.array_equal(*predictions)
            extra["test_accuracy"] = [float(np.mean(pred == y)) for pred in predictions]
        self.record(key, cfg, models, times, same, stats=[stats(m) for m in models], **extra)
        return models

    def incremental(self, key, cfg, n0, warm):
        times = [[], []]
        models = [None, None]
        steps_all = [[], []]
        first_model = first_stats = None
        same = True
        for round_id in range(self.rounds):
            for i in (0, 1) if round_id % 2 == 0 else (1, 0):
                steps, m = self.workers[i].incremental(cfg, n0, 1, warm)
                step_stats = [s[1:] for s in steps]
                if first_model is None:
                    first_model, first_stats = m, step_stats
                same &= exact_models(first_model, m) and step_stats == first_stats
                # As in the incremental protocol, the initial fit is not counted.
                times[i].append(sum(s[0] for s in steps[1:]))
                steps_all[i].append(steps)
                models[i] = m
        self.record(key, cfg, models, times, same, steps=steps_all, n0=n0)


def cv(cmp, names, quick):
    for name in names:
        ds, sp = dsets.load(name), dsets.splits(name)
        for repeat in range(1 if quick else sp.repeats):
            for fold in range(1 if quick else sp.outer_k):
                scores = {(loss, C): [[], []] for loss in LOSSES for C in suite.C_GRID}
                key = dict(protocol="cv", dataset=name, repeat=repeat, fold=fold)
                for inner in range(sp.inner_k):
                    tr = np.flatnonzero((sp.inner[repeat, fold] >= 0) & (sp.inner[repeat, fold] != inner))
                    te = np.flatnonzero(sp.inner[repeat, fold] == inner)
                    sc = dsets.Scaler(ds.meta["scaling"]).fit(ds.X[tr])
                    Xtr, Xte = sc.transform(ds.X[tr]), sc.transform(ds.X[te])
                    cmp.data(Xtr, ds.y[tr])
                    for C in suite.C_GRID:
                        for loss in LOSSES:
                            models = cmp.fit({**key, "stage": "inner", "inner": inner}, FitConfig(C=C, loss=loss))
                            for i, m in enumerate(models):
                                scores[loss, C][i].append(float(np.mean(m.predict(Xte) == ds.y[te])))
                tr = np.flatnonzero(sp.outer[repeat] != fold)
                te = np.flatnonzero(sp.outer[repeat] == fold)
                sc = dsets.Scaler(ds.meta["scaling"]).fit(ds.X[tr])
                Xte = sc.transform(ds.X[te])
                cmp.data(sc.transform(ds.X[tr]), ds.y[tr])
                for loss in LOSSES:
                    chosen = [max(suite.C_GRID, key=lambda C: (np.mean(scores[loss, C][i]), -C)) for i in range(2)]
                    # If selection differs, record both matched-C refits. Accuracy
                    # and exact-result checks will expose the divergence.
                    for C in sorted(set(chosen)):
                        cmp.fit({**key, "stage": "refit", "selected_C": chosen}, FitConfig(C=C, loss=loss),
                                evaluation=(Xte, ds.y[te]))
        print(f"cv {name}: done", flush=True)


def fidelity(cmp, names, quick):
    for name in names:
        ds, sp = dsets.load(name), dsets.splits(name)
        for fold in range(1 if quick else sp.outer_k):
            tr = np.flatnonzero(sp.outer[0] != fold)
            sc = dsets.Scaler(ds.meta["scaling"]).fit(ds.X[tr])
            cmp.data(sc.transform(ds.X[tr]), ds.y[tr])
            for loss in LOSSES:
                for C in suite.FIDELITY_C:
                    key = dict(protocol="fidelity", dataset=name, fold=fold)
                    cmp.fit({**key, "stage": "reference"}, FitConfig(C=C, loss=loss, eps=1e-5, max_iter=200_000),
                            Timing(warmup=0, min_reps=1, max_reps=1, min_seconds=0))
                    for eps in suite.FIDELITY_EPS:
                        cmp.fit({**key, "stage": "candidate"}, FitConfig(C=C, loss=loss, eps=eps))
        print(f"fidelity {name}: done", flush=True)


def incremental(cmp, names, quick):
    for name in names:
        ds, sp = dsets.load(name), dsets.splits(name)
        for fold in range(1 if quick else sp.outer_k):
            order = sp.incremental_order[fold]
            sc = dsets.Scaler(ds.meta["scaling"]).fit(ds.X[order])
            cmp.data(sc.transform(ds.X[order]), ds.y[order])
            n0 = max(len(order) // 2, len(order) - suite.INCREMENTAL_MAX_STEPS)
            for loss in LOSSES:
                for warm in (True, False):
                    cmp.incremental(dict(protocol="incremental", dataset=name, fold=fold,
                                         mode="warm" if warm else "scratch"), FitConfig(C=1, loss=loss), n0, warm)
        print(f"incremental {name}: done", flush=True)


def scaling(cmp, names, quick):
    from sklearn.datasets import make_classification
    for n in suite.SCALING_N:
        for d in suite.SCALING_D:
            inf = max(2, min(20, d // 10))
            X, y = make_classification(n_samples=n, n_features=d, n_informative=inf, n_redundant=inf // 2,
                                       flip_y=0.03, random_state=n * 31 + d)
            y = np.where(y == 1, 1, -1).astype(np.int32)
            cmp.data(dsets.Scaler("standard").fit(X).transform(X), y)
            for loss in LOSSES:
                cmp.fit(dict(protocol="scaling", n=n, d=d), FitConfig(C=1, loss=loss))
        print(f"scaling n={n}: done", flush=True)


def summarize(records):
    groups = {}
    for row in records:
        key = tuple((k, row[k]) for k in ("protocol", "dataset", "loss", "mode", "stage", "eps", "n", "d")
                    if k in row and not (k == "stage" and row["protocol"] == "cv"))
        groups.setdefault(key, []).append(row)
    cells = []
    for key, rows in groups.items():
        ratio = float(np.exp(np.mean(np.log([r["ratio"] for r in rows]))))
        cells.append({**dict(key), "cases": len(rows), "ratio": ratio, "reduction_percent": 100 * (1 - ratio),
                      "exact": all(r["exact"] for r in rows), "slowest_case_ratio": max(r["ratio"] for r in rows)})
    return {"cases": len(records), "all_exact": all(r["exact"] for r in records),
            "slowest_cell_ratio": max((c["ratio"] for c in cells), default=None), "cells": cells}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", type=Path, required=True)
    ap.add_argument("--candidate", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--protocols", nargs="+", choices=PROTOCOLS, default=list(PROTOCOLS))
    ap.add_argument("--datasets", nargs="+")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--quick", action="store_true",
                    help="first outer fold and repeat only (all inner folds, C values and the full scaling grid)")
    args = ap.parse_args()
    if args.rounds < 2:
        ap.error("at least two rounds are required to alternate execution order")
    names = args.datasets or list(dsets.manifest())
    if len(names) != len(set(names)) or len(args.protocols) != len(set(args.protocols)):
        ap.error("datasets and protocols must not contain duplicates")
    args.out.mkdir(parents=True, exist_ok=False)
    cmp = Comparison(args)
    env = {**suite.environment(), "affinity": suite.cpu_affinity(), "argv": sys.argv[1:],
           "binary_paths": [str(p) for p in cmp.paths], "binary_sha256": cmp.hashes,
           "comparison_sha256": digest(__file__),
           "quick": args.quick, "rounds": args.rounds,
           "data_sha256": {name: digest(dsets.DATA / f"{name}.svm") for name in names},
           "split_sha256": {name: digest(dsets.SPLITS / f"{name}.json") for name in names}}
    (args.out / "env.json").write_text(json.dumps(env, indent=2) + "\n")
    try:
        for protocol in args.protocols:
            globals()[protocol](cmp, names, args.quick)
    finally:
        cmp.close()
    summary = summarize(cmp.records)
    expected = {"cv": 0, "fidelity": 0, "incremental": 0,
                "scaling": len(suite.SCALING_N) * len(suite.SCALING_D) * len(LOSSES)}
    for name in names:
        sp = dsets.splits(name)
        folds = 1 if args.quick else sp.outer_k
        repeats = 1 if args.quick else sp.repeats
        expected["cv"] += folds * repeats * len(LOSSES) * (sp.inner_k * len(suite.C_GRID) + 1)
        expected["fidelity"] += folds * len(LOSSES) * len(suite.FIDELITY_C) * (1 + len(suite.FIDELITY_EPS))
        expected["incremental"] += folds * len(LOSSES) * 2
    counts = {protocol: sum(r["protocol"] == protocol for r in cmp.records) for protocol in args.protocols}
    summary["coverage"] = {p: {"actual": counts[p], "expected": expected[p]} for p in args.protocols}
    summary["expected_coverage"] = all(counts[p] == expected[p] for p in args.protocols)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "cells"}, indent=2))


if __name__ == "__main__":
    main()
