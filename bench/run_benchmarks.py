#!/usr/bin/env python3
"""Runs the benchmark protocols and appends raw records to <out>/raw/*.jsonl.gz.

Protocols
  cv           nested cross-validation: repeated stratified k-fold outer loop,
               C chosen per outer fold by an inner stratified k-fold search.
               Every fit is timed, so this also yields paired speed data.
  fidelity     how close each solver gets to the true optimum, certified by a
               duality gap from a tight-tolerance reference solve.
  incremental  adding examples one at a time: femtocut warm-start updates vs
               retraining from scratch (femtocut and LIBLINEAR).
  scaling      training time on synthetic data over a grid of n and d.

All implementations see identical folds, scaled data and hyperparameters; only
the training call differs. A finished (protocol, dataset) pair is recorded, so
an interrupted run resumes where it stopped.

  bench/.venv/bin/python -I bench/run_benchmarks.py --out bench/results/<name>
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import math
import os
import platform
import subprocess
import sys
import time
import tomllib
from pathlib import Path

# Single-threaded BLAS: idle BLAS worker threads spin and would add noise to
# the timings of the (single-threaded) solvers. Must be set before numpy loads.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svmbench import datasets as dsets  # noqa: E402
from svmbench import impls, metrics  # noqa: E402
from svmbench.impls import FitConfig, Timing  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
C_GRID = [2.0 ** k for k in range(-6, 7, 2)]
DEFAULT_METHODS = ["femtocut/squared_hinge", "liblinear/squared_hinge", "femtocut/hinge", "liblinear/hinge",
                   "libsvm/hinge"]


class Sink:
    """Append-only gzip JSONL per protocol, with per-dataset completion markers."""

    def __init__(self, out: Path, protocol: str):
        self.path = out / "raw" / f"{protocol}.jsonl.gz"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.done = set()
        if self.path.exists():
            with gzip.open(self.path, "rt") as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("kind") == "done":
                        self.done.add(r["dataset"])
        self.buf = []

    def add(self, rec: dict):
        self.buf.append(json.dumps(rec, separators=(",", ":")))

    def finish(self, dataset: str):
        self.add({"kind": "done", "dataset": dataset, "time": dt.datetime.now().isoformat(timespec="seconds")})
        with gzip.open(self.path, "at") as f:
            f.write("\n".join(self.buf) + "\n")
        self.buf = []
        self.done.add(dataset)


def parse_methods(spec: list[str]) -> list[tuple[str, str]]:
    out = []
    for m in spec:
        impl, loss = m.split("/")
        out.append((impl, loss))
    return out


def fit_record(f, **kw) -> dict:
    r = dict(kw)
    r.update(time=f.time, reps=len(f.times), time_min=float(min(f.times)), passes=f.passes, converged=f.converged)
    if f.info:
        r["info"] = f.info
    return r


# --------------------------------------------------------------------------- cv

def run_cv(names, methods, out: Path, repeats: int | None, libsvm_repeats: int, timing: Timing):
    sink = Sink(out, "cv")
    impl_names = sorted({i for i, _ in methods})
    for name in names:
        if name in sink.done:
            print(f"cv {name}: already done", file=sys.stderr)
            continue
        ds = dsets.load(name)
        sp = dsets.splits(name)
        R = min(repeats or sp.repeats, sp.repeats)
        t_start = time.time()
        live = {i: impls.make(i) for i in impl_names}
        try:
            for r in range(R):
                for k in range(sp.outer_k):
                    active = [(i, l) for i, l in methods if not (i == "libsvm" and r >= libsvm_repeats)]
                    tr = np.flatnonzero(sp.outer[r] != k)
                    te = np.flatnonzero(sp.outer[r] == k)
                    inner_acc = {m: {C: [] for C in C_GRID} for m in active}
                    for j in range(sp.inner_k):
                        itr = np.flatnonzero((sp.inner[r, k] >= 0) & (sp.inner[r, k] != j))
                        ite = np.flatnonzero(sp.inner[r, k] == j)
                        sc = dsets.Scaler(ds.meta["scaling"]).fit(ds.X[itr])
                        Xtr, Xte = sc.transform(ds.X[itr]), sc.transform(ds.X[ite])
                        for i in {i for i, _ in active}:
                            live[i].set_data(Xtr, ds.y[itr])
                        for C in C_GRID:
                            for impl, loss in active:
                                f = live[impl].fit(FitConfig(C=C, loss=loss), timing)
                                acc = float(np.mean(f.predict(Xte) == ds.y[ite]))
                                inner_acc[(impl, loss)][C].append(acc)
                                sink.add(fit_record(f, kind="fit", dataset=name, impl=impl, loss=loss, repeat=r,
                                                    fold=k, inner=j, C=C, n_train=len(itr), inner_accuracy=acc))
                    sc = dsets.Scaler(ds.meta["scaling"]).fit(ds.X[tr])
                    Xtr, Xte = sc.transform(ds.X[tr]), sc.transform(ds.X[te])
                    for i in {i for i, _ in active}:
                        live[i].set_data(Xtr, ds.y[tr])
                    for impl, loss in active:
                        scores = {C: float(np.mean(v)) for C, v in inner_acc[(impl, loss)].items()}
                        best = max(scores.values())
                        C_sel = min(C for C, s in scores.items() if s == best)  # ties -> stronger regularization
                        f = live[impl].fit(FitConfig(C=C_sel, loss=loss), timing)
                        pred = f.predict(Xte)
                        rec = fit_record(f, kind="eval", dataset=name, impl=impl, loss=loss, repeat=r, fold=k,
                                         C=C_sel, inner_scores=scores, n_train=len(tr), n_test=len(te),
                                         pred=pred.tolist(), **metrics.classification(ds.y[te], pred))
                        sink.add(rec)
                    # Majority-class baseline for context.
                    vals, cnt = np.unique(ds.y[tr], return_counts=True)
                    pred = np.full(len(te), vals[np.argmax(cnt)])
                    sink.add({"kind": "eval", "dataset": name, "impl": "majority", "loss": "-", "repeat": r,
                              "fold": k, "n_train": len(tr), "n_test": len(te), "pred": pred.tolist(),
                              **metrics.classification(ds.y[te], pred)})
                    # True labels, once per fold, so reports need not reload data.
                    sink.add({"kind": "truth", "dataset": name, "repeat": r, "fold": k, "y": ds.y[te].tolist()})
        finally:
            for v in live.values():
                v.close()
        sink.finish(name)
        print(f"cv {name}: {time.time() - t_start:.1f}s", file=sys.stderr)


# --------------------------------------------------------------------- fidelity

FIDELITY_C = [2.0 ** -4, 1.0, 2.0 ** 4]
FIDELITY_EPS = [0.1, 0.01]


def run_fidelity(names, out: Path, timing: Timing):
    sink = Sink(out, "fidelity")
    for name in names:
        if name in sink.done:
            print(f"fidelity {name}: already done", file=sys.stderr)
            continue
        ds = dsets.load(name)
        sp = dsets.splits(name)
        t_start = time.time()
        femtocut, ll = impls.Femtocut(), impls.Liblinear()
        try:
            for k in range(sp.outer_k):
                tr = np.flatnonzero(sp.outer[0] != k)
                te = np.flatnonzero(sp.outer[0] == k)
                sc = dsets.Scaler(ds.meta["scaling"]).fit(ds.X[tr])
                Xtr, Xte, ytr = sc.transform(ds.X[tr]), sc.transform(ds.X[te]), ds.y[tr]
                femtocut.set_data(Xtr, ytr)
                ll.set_data(Xtr, ytr)
                for loss in ("squared_hinge", "hinge"):
                    for C in FIDELITY_C:
                        ref = femtocut.fit(FitConfig(C=C, loss=loss, eps=1e-5, max_iter=200_000),
                                       Timing(warmup=0, min_reps=1, max_reps=1, min_seconds=0))
                        dual = ref.objectives[:, 1]
                        ref_primal = metrics.primal_objectives(ref.W, ref.labels, Xtr, ytr, C, loss, 1.0)
                        ref_pred = ref.predict(Xte)
                        base = dict(dataset=name, fold=k, loss=loss, C=C)
                        sink.add({"kind": "reference", **base, "time": ref.time, "passes": ref.passes,
                                  "converged": ref.converged, "dual": dual.tolist(), "primal": ref_primal.tolist(),
                                  "gap_rel": float(np.max((ref_primal - dual) / np.abs(dual)))})
                        for eps in FIDELITY_EPS:
                            for impl in (femtocut, ll):
                                f = impl.fit(FitConfig(C=C, loss=loss, eps=eps), timing)
                                if impl is ll and not np.array_equal(f.labels, ref.labels):
                                    raise RuntimeError(f"label order differs: {f.labels} vs {ref.labels}")
                                P = metrics.primal_objectives(f.W, f.labels, Xtr, ytr, C, loss, 1.0)
                                subopt = (P - dual) / np.abs(dual)
                                w_rel = float(np.linalg.norm(f.W - ref.W) / np.linalg.norm(ref.W))
                                pred = f.predict(Xte)
                                sink.add(fit_record(f, kind="fit", **base, impl=impl.name, eps=eps,
                                                    primal=P.tolist(), subopt_max=float(np.max(subopt)),
                                                    subopt_mean=float(np.mean(subopt)), w_rel_diff=w_rel,
                                                    test_agreement=float(np.mean(pred == ref_pred)),
                                                    test_accuracy=float(np.mean(pred == ds.y[te]))))
        finally:
            femtocut.close()
        sink.finish(name)
        print(f"fidelity {name}: {time.time() - t_start:.1f}s", file=sys.stderr)


# ------------------------------------------------------------------ incremental

INCREMENTAL_MAX_STEPS = 200


def run_incremental(names, out: Path, losses):
    sink = Sink(out, "incremental")
    for name in names:
        if name in sink.done:
            print(f"incremental {name}: already done", file=sys.stderr)
            continue
        ds = dsets.load(name)
        sp = dsets.splits(name)
        t_start = time.time()
        femtocut, ll = impls.Femtocut(), impls.Liblinear()
        try:
            for k in range(sp.outer_k):
                order = sp.incremental_order[k]
                te = np.flatnonzero(sp.outer[0] == k)
                sc = dsets.Scaler(ds.meta["scaling"]).fit(ds.X[order])
                Xs, ys, Xte = sc.transform(ds.X[order]), ds.y[order], sc.transform(ds.X[te])
                n = len(order)
                n0 = max(n // 2, n - INCREMENTAL_MAX_STEPS)
                femtocut.set_data(Xs, ys)
                for loss in losses:
                    cfg = FitConfig(C=1.0, loss=loss)
                    base = dict(dataset=name, fold=k, loss=loss, C=1.0, n0=n0, n=n, batch=1)
                    finals = {}
                    for warm in (True, False):
                        steps, model = femtocut.incremental(cfg, n0, 1, warm)
                        t = np.array([s[0] for s in steps[1:]])
                        p = np.array([s[1] for s in steps[1:]])
                        method = "femtocut-warm" if warm else "femtocut-scratch"
                        finals[method] = model
                        sink.add({"kind": "run", **base, "method": method, "initial_time": steps[0][0],
                                  "total": float(t.sum()), "mean": float(t.mean()), "median": float(np.median(t)),
                                  "p90": float(np.quantile(t, 0.9)), "max": float(t.max()),
                                  "passes_mean": float(p.mean()), "all_converged": all(s[2] for s in steps)})
                    # LIBLINEAR has no update API: retrain on the growing prefix.
                    times = []
                    for m in range(n0, n + 1):
                        ll.set_data(Xs[:m], ys[:m])
                        f = ll.fit(cfg, Timing(warmup=0, min_reps=1, max_reps=1, min_seconds=0))
                        times.append(f.time)
                    finals["liblinear-scratch"] = f
                    t = np.array(times[1:])
                    sink.add({"kind": "run", **base, "method": "liblinear-scratch", "initial_time": times[0],
                              "total": float(t.sum()), "mean": float(t.mean()), "median": float(np.median(t)),
                              "p90": float(np.quantile(t, 0.9)), "max": float(t.max())})
                    P = {m: float(metrics.primal_objectives(f.W, f.labels, Xs, ys, 1.0, loss, 1.0).sum())
                         for m, f in finals.items()}
                    preds = {m: f.predict(Xte) for m, f in finals.items()}
                    sink.add({"kind": "final", **base, "primal": P,
                              "test_accuracy": {m: float(np.mean(p == ds.y[te])) for m, p in preds.items()},
                              "agreement_warm_vs_scratch": float(np.mean(preds["femtocut-warm"]
                                                                         == preds["femtocut-scratch"])),
                              "agreement_warm_vs_liblinear": float(np.mean(preds["femtocut-warm"]
                                                                           == preds["liblinear-scratch"]))})
        finally:
            femtocut.close()
        sink.finish(name)
        print(f"incremental {name}: {time.time() - t_start:.1f}s", file=sys.stderr)


# ---------------------------------------------------------------------- scaling

SCALING_N = [50, 100, 200, 500, 1000, 2000, 5000]
SCALING_D = [10, 30, 100, 300, 1000]


def run_scaling(out: Path, methods, timing: Timing):
    from sklearn.datasets import make_classification

    sink = Sink(out, "scaling")
    if "scaling" in sink.done:
        print("scaling: already done", file=sys.stderr)
        return
    impl_names = sorted({i for i, _ in methods})
    live = {i: impls.make(i) for i in impl_names}
    try:
        for n in SCALING_N:
            for d in SCALING_D:
                t_start = time.time()
                inf = max(2, min(20, d // 10))
                X, y = make_classification(n_samples=n, n_features=d, n_informative=inf, n_redundant=inf // 2,
                                           flip_y=0.03, random_state=n * 31 + d)
                y = np.where(y == 1, 1, -1).astype(np.int32)
                X = dsets.Scaler("standard").fit(X).transform(X)
                for i in impl_names:
                    live[i].set_data(X, y)
                for impl, loss in methods:
                    f = live[impl].fit(FitConfig(C=1.0, loss=loss), timing)
                    sink.add(fit_record(f, kind="fit", n=n, d=d, impl=impl, loss=loss, C=1.0))
                print(f"scaling n={n} d={d}: {time.time() - t_start:.1f}s", file=sys.stderr)
    finally:
        for v in live.values():
            v.close()
    sink.finish("scaling")


# -------------------------------------------------------------------------- env

def sh(*cmd) -> str | None:
    try:
        return subprocess.run(cmd, capture_output=True, text=True, check=True, cwd=ROOT).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def source_hash() -> str:
    """SHA-256 over the code that produces the results, so a report can be tied
    to exact sources even when they are not committed."""
    import hashlib

    h = hashlib.sha256()
    files = sorted([*ROOT.glob("src/**/*.rs"), ROOT / "Cargo.toml", ROOT / "examples" / "bench_worker.rs",
                    *ROOT.glob("bench/svmbench/*.py"), ROOT / "bench" / "run_benchmarks.py"])
    for f in files:
        h.update(str(f.relative_to(ROOT)).encode() + b"\0" + f.read_bytes() + b"\0")
    return h.hexdigest()


def environment() -> dict:
    cpu = None
    try:
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    except OSError:
        cpu = sh("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor()
    governor = None
    try:
        governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor").read_text().strip()
    except OSError:
        pass
    import liblinear
    import libsvm
    import scipy
    import sklearn
    from importlib.metadata import version

    return {
        "date": dt.datetime.now().isoformat(timespec="seconds"),
        "cpu": cpu, "cores": os.cpu_count(), "cpu_governor": governor,
        "os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
        "rustc": sh("rustc", "-V"),
        "femtocut_version": tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"],
        "source_sha256": source_hash(),
        "python": platform.python_version(), "numpy": np.__version__, "scipy": scipy.__version__,
        "scikit-learn": sklearn.__version__,
        "liblinear-official": version("liblinear-official"), "libsvm-official": version("libsvm-official"),
        "c_grid": C_GRID,
    }


def cpu_affinity() -> list[int] | None:
    """None means this platform cannot report hard CPU affinity."""
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--protocols", default="cv,fidelity,incremental,scaling")
    ap.add_argument("--datasets", nargs="*", help="default: every dataset in bench/datasets.json")
    ap.add_argument("--methods", nargs="*", default=DEFAULT_METHODS, help="impl/loss pairs for cv and scaling")
    ap.add_argument("--repeats", type=int, help="limit outer CV repetitions (default: all in the splits)")
    ap.add_argument("--libsvm-repeats", type=int, default=1, help="outer repetitions that include libsvm")
    ap.add_argument("--min-seconds", type=float, default=0.02, help="timed runs continue until this much time")
    ap.add_argument("--cpu", type=int, help="pin this process and the femtocut worker to one CPU core")
    args = ap.parse_args()
    if args.cpu is not None:
        if not hasattr(os, "sched_setaffinity"):
            ap.error("--cpu requires OS support for hard CPU affinity; omit it for an unpinned run")
        os.sched_setaffinity(0, {args.cpu})

    names = args.datasets or list(dsets.manifest())
    methods = parse_methods(args.methods)
    timing = Timing(min_seconds=args.min_seconds)
    args.out.mkdir(parents=True, exist_ok=True)
    env_path = args.out / "env.json"
    envs = json.loads(env_path.read_text()) if env_path.exists() else []
    env = environment()
    if any(run.get("source_sha256") != env["source_sha256"] for run in envs):
        ap.error("source changed since this run started; use a fresh output directory")
    envs.append({**env, "argv": sys.argv[1:], "affinity": cpu_affinity()})
    env_path.write_text(json.dumps(envs, indent=1) + "\n")

    protocols = args.protocols.split(",")
    if "cv" in protocols:
        run_cv(names, methods, args.out, args.repeats, args.libsvm_repeats, timing)
    if "fidelity" in protocols:
        run_fidelity(names, args.out, timing)
    if "incremental" in protocols:
        run_incremental(names, args.out, ["squared_hinge", "hinge"])
    if "scaling" in protocols:
        run_scaling(args.out, [(i, l) for i, l in methods if i != "libsvm"], timing)


if __name__ == "__main__":
    main()
