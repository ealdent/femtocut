#!/usr/bin/env python3
"""Summarizes raw benchmark records into REPORT.md and summary.json.

  bench/.venv/bin/python -I bench/report.py bench/results/<name>
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from svmbench import datasets as dsets  # noqa: E402
from svmbench import stats  # noqa: E402

LOSS_SHORT = {"squared_hinge": "Squared hinge", "hinge": "Hinge"}


def load(out: Path, protocol: str) -> list[dict]:
    p = out / "raw" / f"{protocol}.jsonl.gz"
    if not p.exists():
        return []
    with gzip.open(p, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def fmt_time(s: float | None) -> str:
    if s is None or not np.isfinite(s):
        return "-"
    if s < 1e-3:
        return f"{s * 1e6:.0f} µs"
    if s < 1:
        return f"{s * 1e3:.2f} ms" if s < 1e-2 else f"{s * 1e3:.1f} ms"
    return f"{s:.2f} s"


def pct(x: float, digits: int = 1) -> str:
    return f"{100 * x:.{digits}f}"


def table(header: list[str], rows: list[list[str]], align: str | None = None) -> str:
    align = align or "l" + "r" * (len(header) - 1)
    sep = ["---:" if a == "r" else ":---" for a in align]
    lines = ["| " + " | ".join(header) + " |", "| " + " | ".join(sep) + " |"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def ds_order(manifest: dict, names) -> list[str]:
    real = [n for n in manifest if not n.startswith("syn_") and n in names]
    syn = [n for n in manifest if n.startswith("syn_") and n in names]
    return real + syn


# ---------------------------------------------------------------------------- cv

def cv_section(recs, manifest, summary) -> str:
    if not recs:
        return ""
    evals = defaultdict(dict)  # (ds, impl, loss) -> {(r, k): rec}
    fits = []
    for r in recs:
        if r["kind"] == "eval":
            evals[(r["dataset"], r["impl"], r["loss"])][(r["repeat"], r["fold"])] = r
        if r["kind"] in ("fit", "eval") and r.get("impl") not in (None, "majority"):
            fits.append(r)
    names = ds_order(manifest, {k[0] for k in evals})
    out = []

    def acc_cell(e):
        a = np.array([v["accuracy"] for v in e.values()])
        return f"{pct(a.mean())} ± {pct(a.std(ddof=1) if len(a) > 1 else 0.0)}"

    def compare(a, b):
        keys = sorted(set(a) & set(b))
        if not keys:
            return None
        d = np.array([a[k]["accuracy"] - b[k]["accuracy"] for k in keys])
        ntr = np.mean([a[k]["n_train"] for k in keys])
        nte = np.mean([a[k]["n_test"] for k in keys])
        t = stats.corrected_repeated_cv_ttest(d, ntr, nte)
        pa = np.concatenate([a[k]["pred"] for k in keys])
        pb = np.concatenate([b[k]["pred"] for k in keys])
        t["agreement"] = float(np.mean(pa == pb))
        t["pairs"] = len(keys)
        return t

    summary["cv"] = {}
    for loss, others in (("squared_hinge", ["liblinear"]), ("hinge", ["liblinear", "libsvm"])):
        rows = []
        for name in names:
            m = manifest[name]
            mine = evals.get((name, "femtocut", loss))
            if not mine:
                continue
            maj = evals.get((name, "majority", "-"), {})
            row = [name, str(m["n"]), str(m["d"]), str(m["classes"]),
                   pct(np.mean([v["accuracy"] for v in maj.values()])) if maj else "-", acc_cell(mine)]
            for o in others:
                theirs = evals.get((name, o, loss))
                if not theirs:
                    row += ["-", "-", "-"]
                    continue
                c = compare(mine, theirs)
                row += [acc_cell(theirs), f"{c['mean'] * 100:+.2f} [{c['ci_low'] * 100:+.2f}, {c['ci_high'] * 100:+.2f}]",
                        pct(c["agreement"])]
                summary["cv"].setdefault(name, {})[f"{loss}/femtocut-vs-{o}"] = c
            summary["cv"].setdefault(name, {})[f"{loss}/femtocut"] = {
                "accuracy_mean": float(np.mean([v["accuracy"] for v in mine.values()])),
                "balanced_accuracy_mean": float(np.mean([v["balanced_accuracy"] for v in mine.values()])),
                "folds": len(mine)}
            rows.append(row)
        header = ["dataset", "n", "d", "K", "majority", "femtocut"]
        for o in others:
            header += [o, "Δ acc (pp) [95% CI]", "same pred %"]
        out.append(f"### {LOSS_SHORT[loss]}\n\n" + table(header, rows))

    # Speed from every paired fit (inner-loop fits for all C, plus final refits).
    by = defaultdict(dict)
    for f in fits:
        key = (f["dataset"], f["loss"], f["repeat"], f["fold"], f.get("inner", -1), f["C"], f["kind"])
        by[key][f["impl"]] = f
    speed_rows = []
    summary["speed"] = {}
    for loss, other in (("squared_hinge", "liblinear"), ("hinge", "liblinear"), ("hinge", "libsvm")):
        rows = []
        per_ds = []
        for name in names:
            pairs = [(v["femtocut"], v[other], (k[2], k[3])) for k, v in by.items()
                     if k[0] == name and k[1] == loss and "femtocut" in v and other in v]
            if not pairs:
                continue
            t_me = np.array([p[0]["time"] for p in pairs])
            t_ot = np.array([p[1]["time"] for p in pairs])
            clusters = np.array([hash(p[2]) for p in pairs])
            g, lo, hi = stats.cluster_bootstrap_geomean(t_ot / t_me, clusters)
            me_nc = np.mean([p[0]["converged"] is False for p in pairs])
            ot_nc = np.mean([bool(p[1].get("info", {}).get("max_iter_hit")) for p in pairs]) if other == "liblinear" else None
            per_ds.append(g)
            rows.append([name, str(len(pairs)), fmt_time(np.median(t_me)), fmt_time(np.median(t_ot)),
                         f"{g:.2f}× [{lo:.2f}, {hi:.2f}]", pct(me_nc), "-" if ot_nc is None else pct(ot_nc)])
            summary["speed"].setdefault(f"{loss}/vs-{other}", {})[name] = {
                "fits": len(pairs), "median_time_femtocut": float(np.median(t_me)),
                f"median_time_{other}": float(np.median(t_ot)), "speedup_geomean": g, "ci": [lo, hi],
                "femtocut_max_iter_rate": float(me_nc)}
        if rows:
            overall = stats.geomean(per_ds)
            summary["speed"].setdefault(f"{loss}/vs-{other}", {})["_geomean_over_datasets"] = overall
            speed_rows.append(
                f"### {LOSS_SHORT[loss]}: femtocut vs {other}\n\n"
                f"Geometric mean speedup over datasets: **{overall:.2f}×**.\n\n"
                + table(["dataset", "paired fits", "femtocut median", f"{other} median", "speedup [95% CI]",
                         "femtocut hit max_iter %", f"{other} hit max_iter %"], rows))
    return ("## Generalization (nested cross-validation)\n\n"
            "Outer-fold test accuracy (%, mean ± sd over repeats × folds). C is chosen per outer fold by inner CV "
            "over C ∈ {2^-6, 2^-4, …, 2^6}, separately for each implementation. Δ is femtocut minus the other "
            "implementation, with a 95% CI from the corrected repeated-CV t-test. \"same pred\" is the share of test "
            "rows where both predicted the same label. LIBSVM (linear kernel; unregularized intercept, one-vs-one) "
            "runs on fewer repeats, and Δ uses only the shared folds.\n\n"
            + "\n\n".join(out)
            + "\n\n## Training speed (all fits from the nested CV)\n\n"
            "Every fit in the CV run (each inner fold × C, plus the final refit) is a paired observation: same "
            "training rows, same C, same tolerance (eps = 0.1). Speedup = other time / femtocut time, summarized "
            "by the geometric mean with a 95% bootstrap CI that resamples whole outer folds. Times are the median "
            "of repeated runs after one warm-up run.\n\n"
            + "\n\n".join(speed_rows))


# ---------------------------------------------------------------------- fidelity

def fidelity_section(recs, manifest, summary) -> str:
    if not recs:
        return ""
    refs = [r for r in recs if r["kind"] == "reference"]
    fits = [r for r in recs if r["kind"] == "fit"]
    names = ds_order(manifest, {r["dataset"] for r in fits})
    rows = []
    summary["fidelity"] = {}
    for loss in ("squared_hinge", "hinge"):
        for eps in sorted({r["eps"] for r in fits}, reverse=True):
            for name in names:
                sel = [r for r in fits if r["dataset"] == name and r["loss"] == loss and r["eps"] == eps]
                if not sel:
                    continue
                ref_gap = max(r["gap_rel"] for r in refs if r["dataset"] == name and r["loss"] == loss)
                row = [name, LOSS_SHORT[loss], f"{eps:g}", f"{ref_gap:.0e}"]
                for impl in ("femtocut", "liblinear"):
                    s = [r for r in sel if r["impl"] == impl]
                    so = np.array([r["subopt_max"] for r in s])
                    ag = np.mean([r["test_agreement"] for r in s])
                    row += [f"{np.median(so):.1e}", f"{so.max():.1e}", pct(ag)]
                    summary["fidelity"].setdefault(name, {})[f"{loss}/eps={eps:g}/{impl}"] = {
                        "subopt_median": float(np.median(so)), "subopt_max": float(so.max()),
                        "test_agreement_with_reference": float(ag)}
                rows.append(row)
    gaps = np.array([r["gap_rel"] for r in refs])
    nconv = sum(1 for r in refs if not r["converged"])
    return ("## Solver fidelity\n\n"
            "For each dataset, loss, C ∈ {1/16, 1, 16} and outer fold of the first repeat, a reference solve "
            "(femtocut, eps = 1e-5) provides a dual objective D. Since D ≤ P* ≤ P(w), (P(w) − D) / D is a "
            "certified upper bound on each solver's relative suboptimality, independent of which solver is "
            "trusted. Values are the median and max over folds and C of the worst one-vs-rest subproblem. "
            "\"agree\" is the share of test predictions identical to the reference model.\n\n"
            "How to read large values: eps bounds the projected gradient of the dual, not the objective. "
            "The objective gap it allows grows with n·C (roughly n·C·eps² for the squared hinge and 2·n·C·eps "
            "for the hinge loss), while P* is small when the data is nearly separable. So at eps = 0.1 and "
            "C = 16 a relative gap above 1 is within the stopping rule for both solvers, and the two "
            "implementations should be compared with each other, row by row. \"ref gap\" is the largest "
            "certified gap of the reference solves themselves (over folds and C); every bound in that row is "
            "at least that loose.\n\n"
            f"Reference solves: {len(refs)}; median certified gap {np.median(gaps):.1e}, max {gaps.max():.1e}; "
            f"{nconv} hit the pass limit.\n\n"
            + table(["dataset", "loss", "eps", "ref gap", "femtocut median", "femtocut max", "femtocut agree %",
                     "liblinear median", "liblinear max", "liblinear agree %"], rows, "lllrrrrrrr"))


# -------------------------------------------------------------------- incremental

def incremental_section(recs, manifest, summary) -> str:
    if not recs:
        return ""
    runs = [r for r in recs if r["kind"] == "run"]
    finals = [r for r in recs if r["kind"] == "final"]
    names = ds_order(manifest, {r["dataset"] for r in runs})
    out = []
    summary["incremental"] = {}
    for loss in ("squared_hinge", "hinge"):
        rows = []
        for name in names:
            sel = [r for r in runs if r["dataset"] == name and r["loss"] == loss]
            if not sel:
                continue
            mean = {m: np.mean([r["mean"] for r in sel if r["method"] == m])
                    for m in ("femtocut-warm", "femtocut-scratch", "liblinear-scratch")}
            p90 = np.mean([r["p90"] for r in sel if r["method"] == "femtocut-warm"])
            fin = [r for r in finals if r["dataset"] == name and r["loss"] == loss]
            rel = [abs(f["primal"]["femtocut-warm"] - f["primal"]["femtocut-scratch"]) / f["primal"]["femtocut-scratch"]
                   for f in fin]
            agree = np.mean([f["agreement_warm_vs_scratch"] for f in fin])
            steps = sel[0]["n"] - sel[0]["n0"]
            rows.append([name, f"{sel[0]['n0']}→{sel[0]['n']}", fmt_time(mean["femtocut-warm"]), fmt_time(p90),
                         fmt_time(mean["femtocut-scratch"]), fmt_time(mean["liblinear-scratch"]),
                         f"{mean['femtocut-scratch'] / mean['femtocut-warm']:.1f}×",
                         f"{mean['liblinear-scratch'] / mean['femtocut-warm']:.1f}×",
                         f"{np.median(rel):.1e}", pct(agree)])
            summary["incremental"].setdefault(name, {})[loss] = {
                "steps_per_fold": steps, "mean_update_time": mean, "warm_p90": float(p90),
                "speedup_vs_femtocut_scratch": float(mean["femtocut-scratch"] / mean["femtocut-warm"]),
                "speedup_vs_liblinear_scratch": float(mean["liblinear-scratch"] / mean["femtocut-warm"]),
                "final_objective_rel_diff_median": float(np.median(rel)), "final_agreement": float(agree)}
        if rows:
            out.append(f"### {LOSS_SHORT[loss]}\n\n" + table(
                ["dataset", "train rows", "warm update (mean)", "warm p90", "femtocut retrain", "liblinear retrain",
                 "vs femtocut retrain", "vs liblinear retrain", "final |ΔP|/P", "same pred %"], rows))
    return ("## Incremental updates\n\n"
            "Each outer training fold (first repeat) is shuffled; the model is trained on the first rows, then the "
            "rest are added one at a time (at most 200 additions) with a refit after each. femtocut's update "
            "warm-starts from the previous solution; the baselines retrain from scratch on every prefix. Times are "
            "per addition (add + refit), averaged over additions and folds. C = 1, eps = 0.1. The last two "
            "columns compare the final warm-started model with femtocut trained from scratch on the same rows: "
            "relative primal objective difference and test-set prediction agreement.\n\n" + "\n\n".join(out))


# ------------------------------------------------------------------------ scaling

def scaling_section(recs, summary) -> str:
    fits = [r for r in recs if r["kind"] == "fit"]
    if not fits:
        return ""
    ns = sorted({r["n"] for r in fits})
    ds_ = sorted({r["d"] for r in fits})
    out = []
    summary["scaling"] = {}
    for loss in ("squared_hinge", "hinge"):
        t = {(r["n"], r["d"], r["impl"]): r["time"] for r in fits if r["loss"] == loss}
        if not t:
            continue
        rows = []
        for n in ns:
            row = [str(n)]
            for d in ds_:
                a, b = t.get((n, d, "femtocut")), t.get((n, d, "liblinear"))
                row.append(f"{fmt_time(a)} / {b / a:.1f}×" if a and b else "-")
                if a and b:
                    summary["scaling"].setdefault(loss, {})[f"n={n},d={d}"] = {"femtocut": a, "liblinear": b}
            rows.append(row)
        out.append(f"### {LOSS_SHORT[loss]}\n\n" + table(["n \\ d"] + [str(d) for d in ds_], rows))
    return ("## Scaling (synthetic data)\n\n"
            "Single fits on standardized `make_classification` data (binary, C = 1, eps = 0.1). Each cell: "
            "femtocut time / speedup over LIBLINEAR.\n\n" + "\n\n".join(out))


def datasets_section(manifest, used) -> str:
    rows = []
    for name in ds_order(manifest, used):
        m = manifest[name]
        src = m.get("source", "")
        if m.get("url"):
            src = f"[{src}]({m['url']})"
        rows.append([name, str(m["n"]), str(m["d"]), str(m["classes"]), f"{m['density']:.2f}",
                     "yes" if m["grouped"] else "", m["scaling"], src])
    return ("## Datasets\n\n"
            "\"grouped\": several rows come from one subject or molecule, so folds are split by group "
            "(StratifiedGroupKFold) to avoid leakage between train and test. Scaling is fit on each training "
            "fold only. Full provenance, licenses and checksums: `bench/datasets.json`.\n\n"
            + table(["dataset", "n", "d", "K", "density", "grouped", "scaling", "source"], rows, "lrrrrlll"))


def env_section(out: Path) -> str:
    p = out / "env.json"
    if not p.exists():
        return ""
    e = json.loads(p.read_text())[-1]
    keys = ["femtocut_version", "date", "cpu", "cores", "cpu_governor", "affinity", "os", "rustc", "source_sha256", "python",
            "numpy", "scikit-learn", "liblinear-official", "libsvm-official"]
    return "## Environment\n\n" + "\n".join(f"- {k}: `{e.get(k)}`" for k in keys if k in e) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    args = ap.parse_args()
    manifest = dsets.manifest()
    summary = {}
    cv = load(args.out, "cv")
    fid = load(args.out, "fidelity")
    inc = load(args.out, "incremental")
    sca = load(args.out, "scaling")
    used = {r["dataset"] for r in cv + fid + inc if "dataset" in r and r.get("kind") != "done"}
    parts = ["# femtocut benchmark report",
             "Generated by `bench/report.py` from the raw records in `raw/`. Methodology: `bench/README.md`.",
             env_section(args.out), datasets_section(manifest, used),
             cv_section(cv, manifest, summary), fidelity_section(fid, manifest, summary),
             incremental_section(inc, manifest, summary), scaling_section(sca, summary)]
    (args.out / "REPORT.md").write_text("\n\n".join(p for p in parts if p) + "\n")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    print(f"wrote {args.out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
