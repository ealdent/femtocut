"""Loading datasets, splits and the per-fold feature scaling."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.datasets import load_svmlight_file

BENCH = Path(__file__).resolve().parent.parent
DATA = BENCH / "data"
SPLITS = BENCH / "splits"


def manifest() -> dict:
    # FEMTOCUT_DATASET_MANIFEST selects a copy of datasets.json, for platforms
    # whose numpy or BLAS regenerates the synthetic datasets with other bytes.
    path = Path(os.environ.get("FEMTOCUT_DATASET_MANIFEST", str(BENCH / "datasets.json")))
    return json.loads(path.read_text())["datasets"]


@dataclass
class Dataset:
    name: str
    X: np.ndarray  # dense float64, row-major
    y: np.ndarray  # int32
    groups: np.ndarray | None
    meta: dict


def load(name: str, verify: bool = True) -> Dataset:
    meta = manifest()[name]
    path = DATA / f"{name}.svm"
    if not path.exists():
        raise SystemExit(f"{path} is missing; run bench/prepare_data.py first")
    if verify:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != meta["sha256"]:
            raise SystemExit(f"{path} does not match the SHA-256 in bench/datasets.json")
    X, y = load_svmlight_file(str(path), n_features=meta["d"], zero_based=False)
    X = np.ascontiguousarray(X.toarray(), dtype=np.float64)
    groups = None
    if meta["grouped"]:
        groups = np.array((DATA / f"{name}.groups").read_text().split())
    return Dataset(name, X, y.astype(np.int32), groups, meta)


@dataclass
class Splits:
    outer: np.ndarray  # (repeats, n) fold id
    inner: np.ndarray  # (repeats, outer_k, n) inner fold id, -1 outside the outer training set
    incremental_order: list[np.ndarray]  # per outer fold of repeat 0
    outer_k: int
    inner_k: int

    @property
    def repeats(self) -> int:
        return self.outer.shape[0]


def _decode(s: str) -> np.ndarray:
    return np.array([-1 if c == "." else int(c) for c in s], dtype=np.int64)


def splits(name: str) -> Splits:
    s = json.loads((SPLITS / f"{name}.json").read_text())
    outer = np.array([_decode(o) for o in s["outer"]])
    inner = np.array([[_decode(i) for i in r] for r in s["inner"]])
    order = [np.array(o, dtype=np.int64) for o in s["incremental_order"]]
    return Splits(outer, inner, order, s["outer_k"], s["inner_k"])


class Scaler:
    """Feature scaling fit on training rows only (no test-set leakage).

    standard: zero mean, unit variance (constant features become 0)
    maxabs:   divide by the max |value| (keeps sparse data sparse)
    """

    def __init__(self, kind: str):
        self.kind = kind

    def fit(self, X: np.ndarray) -> "Scaler":
        if self.kind == "standard":
            self.shift = X.mean(axis=0)
            scale = X.std(axis=0)
        elif self.kind == "maxabs":
            self.shift = np.zeros(X.shape[1])
            scale = np.abs(X).max(axis=0)
        else:
            raise ValueError(self.kind)
        scale[scale == 0] = 1.0
        self.scale = scale
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray((X - self.shift) / self.scale)
