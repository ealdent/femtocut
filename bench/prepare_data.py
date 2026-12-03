#!/usr/bin/env python3
"""Fetch, convert and generate the benchmark datasets, and write the CV splits.

Outputs
  bench/data/<name>.svm      LIBSVM-format data (gitignored, reproducible)
  bench/data/<name>.groups   group id per row, for datasets with repeated
                             measurements of one subject/molecule
  bench/datasets.json        metadata, provenance and SHA-256 of every file
  bench/splits/<name>.json   fold assignments used by every implementation

Real datasets come from the UCI Machine Learning Repository (all CC BY 4.0).
Four of them ship with scikit-learn; the rest are downloaded once into
bench/data/raw/ and checked against pinned SHA-256 hashes. Extracting two of
the archives needs `bsdtar` (libarchive, for a .rar) and `gzip` (for a .Z).

Run with the venv interpreter in isolated mode from the repo root:
  bench/.venv/bin/python -I bench/prepare_data.py

Where numpy or BLAS regenerates the synthetic datasets with other bytes (for
example on macOS), --manifest-out writes a copy of the manifest with their
regenerated hashes instead of failing; real datasets must still match. Point
FEMTOCUT_DATASET_MANIFEST at that copy for the benchmark run.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import sklearn
from sklearn import datasets as skd
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

BENCH = Path(__file__).resolve().parent
DATA = BENCH / "data"
RAW = DATA / "raw"
SPLITS = BENCH / "splits"

REPEATS = 5
OUTER_K = 5
INNER_K = 3
SEED = 20261018

UCI = "https://archive.ics.uci.edu/static/public/"
CC_BY = "CC BY 4.0"

# name -> (UCI id, archive path, sha256 of the archive)
DOWNLOADS = {
    "sonar": (151, "151/connectionist+bench+sonar+mines+vs+rocks.zip"),
    "ionosphere": (52, "52/ionosphere.zip"),
    "parkinsons": (174, "174/parkinsons.zip"),
    "heart": (145, "145/statlog+heart.zip"),
    "musk1": (74, "74/musk+version+1.zip"),
    "german": (144, "144/statlog+german+credit+data.zip"),
    "vehicle": (149, "149/statlog+vehicle+silhouettes.zip"),
    "libras": (181, "181/libras+movement.zip"),
    "cnae9": (233, "233/cnae+9.zip"),
    "pd_speech": (470, "470/parkinson+s+disease+classification.zip"),
    "semeion": (178, "178/semeion+handwritten+digit.zip"),
}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fetch(name: str, pinned: dict) -> zipfile.ZipFile:
    """Downloads a UCI archive once into its own directory and verifies it."""
    _, path = DOWNLOADS[name]
    target = RAW / name / "download.zip"
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        print(f"  downloading {UCI + path}", file=sys.stderr)
        with urllib.request.urlopen(UCI + path, timeout=120) as r:
            target.write_bytes(r.read())
    blob = target.read_bytes()
    digest = sha256(blob)
    want = pinned.get(name)
    if want and want != digest:
        raise SystemExit(f"{name}: archive SHA-256 {digest} does not match pinned {want}")
    pinned[name] = digest
    return zipfile.ZipFile(io.BytesIO(blob))


def text(z: zipfile.ZipFile, member: str) -> list[str]:
    return [l for l in z.read(member).decode("latin-1").splitlines() if l.strip()]


def rows_csv(lines, sep=","):
    return [l.strip().split(sep) if sep else l.split() for l in lines]


def binary(labels, positive) -> np.ndarray:
    return np.array([1 if l == positive else -1 for l in labels], dtype=np.int32)


# Each loader returns (X, y, groups or None, info).

def load_sonar(p):
    r = rows_csv(text(fetch("sonar", p), "sonar.all-data"))
    return (np.array([x[:60] for x in r], float), binary([x[60] for x in r], "M"), None,
            "Mines (+1) vs rocks (-1) from sonar returns.")


def load_ionosphere(p):
    r = rows_csv(text(fetch("ionosphere", p), "ionosphere.data"))
    return (np.array([x[:34] for x in r], float), binary([x[34] for x in r], "g"), None,
            "Good (+1) vs bad (-1) radar returns.")


def load_parkinsons(p):
    lines = text(fetch("parkinsons", p), "parkinsons.data")
    header = lines[0].split(",")
    r = rows_csv(lines[1:])
    status = header.index("status")
    feats = [i for i in range(1, len(header)) if i != status]
    X = np.array([[x[i] for i in feats] for x in r], float)
    y = binary([x[status] for x in r], "1")
    groups = np.array([x[0].rsplit("_", 1)[0] for x in r])  # phon_R01_S01_1 -> subject
    return X, y, groups, "Parkinson's (+1) vs healthy (-1) voice recordings; ~6 per subject, grouped by subject."


def load_heart(p):
    r = rows_csv(text(fetch("heart", p), "heart.dat"), None)
    return (np.array([x[:13] for x in r], float), binary([x[13] for x in r], "2"), None,
            "Heart disease present (+1) vs absent (-1).")


def load_musk1(p):
    z = fetch("musk1", p)
    member = RAW / "musk1" / "clean1.data.Z"
    if not member.exists():
        member.write_bytes(z.read("clean1.data.Z"))
    raw = subprocess.run(["gzip", "-dc", str(member)], check=True, capture_output=True).stdout
    r = rows_csv([l for l in raw.decode("latin-1").splitlines() if l.strip()])
    X = np.array([x[2:168] for x in r], float)
    y = binary([x[168].strip(".") for x in r], "1")
    groups = np.array([x[0] for x in r])
    return X, y, groups, "Musk (+1) vs non-musk (-1) molecule conformations; grouped by molecule."


def load_german(p):
    r = rows_csv(text(fetch("german", p), "german.data-numeric"), None)
    return (np.array([x[:24] for x in r], float), binary([x[24] for x in r], "1"), None,
            "Good (+1) vs bad (-1) credit risk; numeric encoding (german.data-numeric).")


def load_vehicle(p):
    z = fetch("vehicle", p)
    r = []
    for part in "abcdefghi":
        r += rows_csv(text(z, f"xa{part}.dat"), None)
    names = sorted({x[18] for x in r})
    return (np.array([x[:18] for x in r], float), np.array([names.index(x[18]) + 1 for x in r], np.int32), None,
            f"Vehicle silhouettes, classes {', '.join(f'{i + 1}={n}' for i, n in enumerate(names))}.")


def load_libras(p):
    r = rows_csv(text(fetch("libras", p), "movement_libras.data"))
    return (np.array([x[:90] for x in r], float), np.array([int(x[90]) for x in r], np.int32), None,
            "Brazilian sign language hand movements, 15 classes.")


def load_cnae9(p):
    r = rows_csv(text(fetch("cnae9", p), "CNAE-9.data"))
    return (np.array([x[1:] for x in r], float), np.array([int(x[0]) for x in r], np.int32), None,
            "Business descriptions (word counts), 9 categories. Sparse.")


def load_pd_speech(p):
    fetch("pd_speech", p)
    rar = RAW / "pd_speech" / "pd_speech_features.rar"
    if not rar.exists():
        rar.write_bytes(zipfile.ZipFile(RAW / "pd_speech" / "download.zip").read("pd_speech_features.rar"))
    raw = subprocess.run(["bsdtar", "-xOf", str(rar), "pd_speech_features.csv"], check=True,
                         capture_output=True).stdout
    lines = [l for l in raw.decode("latin-1").splitlines() if l.strip()]
    header = lines[1].split(",")
    r = rows_csv(lines[2:])
    assert header[0] == "id" and header[-1] == "class", header[:2] + header[-1:]
    X = np.array([x[1:-1] for x in r], float)
    y = binary([x[-1] for x in r], "1")
    groups = np.array([x[0] for x in r])
    return X, y, groups, "Parkinson's (+1) vs healthy (-1) speech features; 3 recordings per subject, grouped by subject."


def load_semeion(p):
    r = rows_csv(text(fetch("semeion", p), "semeion.data"), None)
    a = np.array(r, float)
    return a[:, :256], np.argmax(a[:, 256:], axis=1).astype(np.int32), None, "Handwritten digits, 16x16 binary pixels."


def load_sk(loader, info, relabel=None):
    def f(_):
        X, y = loader(return_X_y=True)
        y = relabel(y) if relabel else y.astype(np.int32)
        return X.astype(float), y, None, info
    return f


def synthetic(n, d, k=2, seed=0):
    def f(_):
        informative = max(2, min(20, round(0.4 * d) if d <= 10 else d // 10))
        redundant = informative // 2
        X, y = skd.make_classification(
            n_samples=n, n_features=d, n_informative=informative, n_redundant=redundant,
            n_classes=k, n_clusters_per_class=2 if k == 2 else 1, flip_y=0.03, class_sep=1.0,
            random_state=seed)
        y = np.where(y == 1, 1, -1).astype(np.int32) if k == 2 else y.astype(np.int32)
        return X, y, None, (f"sklearn make_classification(n={n}, d={d}, classes={k}, informative={informative}, "
                            f"redundant={redundant}, flip_y=0.03, seed={seed}).")
    return f


def uci_meta(name):
    uid, _ = DOWNLOADS[name]
    return {"source": f"UCI ML Repository, dataset {uid}", "url": f"https://archive.ics.uci.edu/dataset/{uid}",
            "license": CC_BY}


SK_META = {"license": CC_BY}

# name -> (loader, scaling, metadata)
DATASETS = {
    "iris": (load_sk(skd.load_iris, "Iris species."), "standard",
             {**SK_META, "source": "UCI ML Repository, dataset 53 (copy bundled with scikit-learn)",
              "url": "https://archive.ics.uci.edu/dataset/53"}),
    "wine": (load_sk(skd.load_wine, "Wine cultivars."), "standard",
             {**SK_META, "source": "UCI ML Repository, dataset 109 (copy bundled with scikit-learn)",
              "url": "https://archive.ics.uci.edu/dataset/109"}),
    "parkinsons": (load_parkinsons, "standard", uci_meta("parkinsons")),
    "sonar": (load_sonar, "standard", uci_meta("sonar")),
    "heart": (load_heart, "standard", uci_meta("heart")),
    "ionosphere": (load_ionosphere, "standard", uci_meta("ionosphere")),
    "libras": (load_libras, "standard", uci_meta("libras")),
    "musk1": (load_musk1, "standard", uci_meta("musk1")),
    "breast_cancer": (load_sk(skd.load_breast_cancer, "Breast cancer diagnosis: malignant (+1) vs benign (-1).",
                              lambda y: np.where(y == 0, 1, -1).astype(np.int32)), "standard",
                      {**SK_META, "source": "UCI ML Repository, dataset 17 (copy bundled with scikit-learn)",
                       "url": "https://archive.ics.uci.edu/dataset/17"}),
    "pd_speech": (load_pd_speech, "standard", uci_meta("pd_speech")),
    "vehicle": (load_vehicle, "standard", uci_meta("vehicle")),
    "german": (load_german, "standard", uci_meta("german")),
    "cnae9": (load_cnae9, "maxabs", uci_meta("cnae9")),
    "semeion": (load_semeion, "standard", uci_meta("semeion")),
    "digits": (load_sk(skd.load_digits, "Handwritten digits, 8x8 pixel counts."), "standard",
               {**SK_META, "source": "UCI ML Repository, dataset 80 test split (copy bundled with scikit-learn)",
                "url": "https://archive.ics.uci.edu/dataset/80"}),
}
for _n in (50, 200, 1000):
    for _d in (10, 100, 1000):
        DATASETS[f"syn_n{_n}_d{_d}"] = (synthetic(_n, _d, seed=_n * 7919 + _d), "standard",
                                        {"source": "synthetic", "license": "n/a"})
DATASETS["syn_k5_n500_d50"] = (synthetic(500, 50, k=5, seed=55), "standard", {"source": "synthetic", "license": "n/a"})


def write_svm(path: Path, X: np.ndarray, y: np.ndarray) -> str:
    out = io.StringIO()
    for xi, yi in zip(X, y):
        nz = np.flatnonzero(xi)
        out.write(str(int(yi)))
        for j in nz:
            out.write(f" {j + 1}:{repr(float(xi[j]))}")
        out.write("\n")
    b = out.getvalue().encode()
    path.write_bytes(b)
    return sha256(b)


def fold_string(assign: np.ndarray) -> str:
    return "".join("." if a < 0 else str(int(a)) for a in assign)


def make_splits(name: str, y: np.ndarray, groups) -> dict:
    n = len(y)
    outer, inner, order = [], [], []
    for r in range(REPEATS):
        seed = SEED + 1000 * r
        if groups is None:
            cv = StratifiedKFold(OUTER_K, shuffle=True, random_state=seed)
            parts = cv.split(np.zeros(n), y)
        else:
            cv = StratifiedGroupKFold(OUTER_K, shuffle=True, random_state=seed)
            parts = cv.split(np.zeros(n), y, groups)
        assign = np.full(n, -1)
        tests = []
        for k, (_, test) in enumerate(parts):
            assign[test] = k
            tests.append(test)
        outer.append(fold_string(assign))
        inner_r, order_r = [], []
        for k in range(OUTER_K):
            train = np.flatnonzero(assign != k)
            if groups is None:
                icv = StratifiedKFold(INNER_K, shuffle=True, random_state=seed + k + 1)
                iparts = icv.split(np.zeros(len(train)), y[train])
            else:
                icv = StratifiedGroupKFold(INNER_K, shuffle=True, random_state=seed + k + 1)
                iparts = icv.split(np.zeros(len(train)), y[train], groups[train])
            ia = np.full(n, -1)
            for j, (_, itest) in enumerate(iparts):
                ia[train[itest]] = j
            inner_r.append(fold_string(ia))
            if r == 0:
                rng = np.random.default_rng(seed + 77 + k)
                order_r.append([int(i) for i in rng.permutation(train)])
        inner.append(inner_r)
        if r == 0:
            order = order_r
    return {"dataset": name, "n": n, "repeats": REPEATS, "outer_k": OUTER_K, "inner_k": INNER_K, "seed": SEED,
            "grouped": groups is not None,
            "outer": outer, "inner": inner,
            "incremental_order": order,
            "format": "outer[r][i] / inner[r][k][i] are fold ids per row ('.' = not in that outer training set); "
                      "incremental_order[k] is a shuffled list of the outer-training rows of repeat 0, fold k."}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", nargs="*", help="dataset names to (re)build")
    ap.add_argument("--resplit", action="store_true", help="regenerate splits even if they exist")
    ap.add_argument("--manifest-out", type=Path,
                    help="write the manifest here, with regenerated hashes for synthetic datasets whose bytes "
                         "differ on this platform, instead of updating bench/datasets.json")
    args = ap.parse_args()

    DATA.mkdir(parents=True, exist_ok=True)
    SPLITS.mkdir(parents=True, exist_ok=True)
    manifest_path = BENCH / "datasets.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"datasets": {}}
    pinned = {k: v["archive_sha256"] for k, v in manifest["datasets"].items() if v.get("archive_sha256")}
    mismatches, regenerated = [], []
    for name, (loader, scaling, meta) in DATASETS.items():
        if args.only and name not in args.only:
            continue
        print(f"{name}", file=sys.stderr)
        X, y, groups, info = loader(pinned)
        assert X.ndim == 2 and len(X) == len(y) and np.isfinite(X).all(), name
        digest = write_svm(DATA / f"{name}.svm", X, y)
        if groups is not None:
            (DATA / f"{name}.groups").write_text("\n".join(map(str, groups)) + "\n")
        old = manifest["datasets"].get(name, {})
        if old.get("sha256") and old["sha256"] != digest:
            if args.manifest_out and name.startswith("syn_"):
                regenerated.append(name)
            else:
                # Keep the pinned hash so the mismatch stays visible on every run.
                mismatches.append(name)
                digest = old["sha256"]
        labels, counts = np.unique(y, return_counts=True)
        entry = {
            "n": int(len(y)), "d": int(X.shape[1]), "classes": int(len(labels)),
            "class_counts": {str(int(l)): int(c) for l, c in zip(labels, counts)},
            "density": round(float(np.count_nonzero(X)) / X.size, 4),
            "grouped": groups is not None,
            "n_groups": int(len(np.unique(groups))) if groups is not None else None,
            "scaling": scaling, "description": info, **meta,
            "sha256": digest,
        }
        if name in pinned:
            entry["archive_sha256"] = pinned[name]
        manifest["datasets"][name] = entry
        split_path = SPLITS / f"{name}.json"
        if args.resplit or not split_path.exists():
            split_path.write_text(json.dumps(make_splits(name, y, groups), indent=1) + "\n")
    manifest["generated_with"] = {"python": sys.version.split()[0], "numpy": np.__version__,
                                  "scikit-learn": sklearn.__version__}
    if args.manifest_out:
        if mismatches:
            raise SystemExit(f"real data differs from the pinned manifest for: {', '.join(mismatches)}; "
                             f"{args.manifest_out} not written")
        manifest["regenerated_synthetic"] = regenerated
        args.manifest_out.parent.mkdir(parents=True, exist_ok=True)
        args.manifest_out.write_text(json.dumps(manifest, indent=1, sort_keys=False) + "\n")
        print(f"wrote {args.manifest_out}; regenerated synthetic hashes: {', '.join(regenerated) or 'none'}",
              file=sys.stderr)
        return
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=False) + "\n")
    if mismatches:
        raise SystemExit(f"processed data differs from the pinned manifest for: {', '.join(mismatches)} "
                         "(different numpy/scikit-learn version?) - results may not be comparable")


if __name__ == "__main__":
    main()
