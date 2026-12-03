"""Adapters that train each SVM implementation and time only its training call.

femtocut     runs in a separate process (target/release/examples/bench_worker)
             and times itself in-process: copying rows into the trainer + fit.
liblinear    the official Python bindings; the timed region is the C `train()`
             call, excluding the Python-side conversion to its sparse format.
libsvm       linear kernel C-SVC via the official bindings; same timing rule.

LIBLINEAR and LIBSVM print progress through a callback. Both are pointed at
libc's `strlen` (a no-op for this purpose) so timings include no Python
callback overhead.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import struct
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
WORKER = ROOT / "target" / "release" / "examples" / "bench_worker"

LOSS_CODE = {"squared_hinge": 1, "hinge": 3}


@dataclass(frozen=True)
class FitConfig:
    C: float
    loss: str = "squared_hinge"
    bias: float = 1.0
    eps: float = 0.1
    max_iter: int = 1000  # femtocut only; LIBLINEAR's limit is fixed at 300 inside train()
    seed: int = 1


@dataclass(frozen=True)
class Timing:
    """Untimed warm-up runs, then timed runs until min_reps and min_seconds are
    both met (or max_reps is reached). The median is reported."""

    warmup: int = 1
    min_reps: int = 1
    max_reps: int = 25
    min_seconds: float = 0.02


@dataclass
class Fitted:
    labels: np.ndarray  # model order; binary: labels[0] is the positive class
    W: np.ndarray | None  # (n_weight_vectors, d + 1), last column = weight of the bias feature
    bias: float
    times: list = field(default_factory=list)  # seconds per timed run
    passes: int | None = None
    converged: bool | None = None
    objectives: np.ndarray | None = None  # (subproblems, 2) primal, dual (femtocut only)
    info: dict = field(default_factory=dict)
    _predict: object = None

    @property
    def time(self) -> float:
        return float(np.median(self.times))

    def decision(self, X: np.ndarray) -> np.ndarray:
        d = X.shape[1]
        return X @ self.W[:, :d].T + self.W[:, d] * self.bias

    def predict(self, X: np.ndarray) -> np.ndarray:
        if self._predict is not None:
            return self._predict(X)
        dec = self.decision(X)
        if len(self.labels) == 2:
            return np.where(dec[:, 0] > 0, self.labels[0], self.labels[1])
        return self.labels[np.argmax(dec, axis=1)]


class Femtocut:
    name = "femtocut"

    def __init__(self, worker: Path | None = None):
        worker = WORKER if worker is None else Path(worker)
        if not worker.exists():
            raise SystemExit(f"{worker} not found; run `cargo build --release --example bench_worker`")
        self.p = subprocess.Popen([str(worker)], stdin=subprocess.PIPE, stdout=subprocess.PIPE)
        self.d = None

    def close(self):
        if self.p.poll() is None:
            self.p.stdin.write(b"Q")
            self.p.stdin.flush()
            self.p.wait(timeout=10)

    def _read(self, n: int) -> bytes:
        b = self.p.stdout.read(n)
        if len(b) != n:
            raise RuntimeError("femtocut worker exited unexpectedly")
        return b

    def _status(self):
        s = self._read(1)
        if s == b"E":
            (n,) = struct.unpack("<I", self._read(4))
            raise RuntimeError("femtocut worker: " + self._read(n).decode())
        assert s == b"K", s

    def set_data(self, X: np.ndarray, y: np.ndarray):
        X = np.ascontiguousarray(X, dtype="<f8")
        self.d = X.shape[1]
        self.p.stdin.write(b"D" + struct.pack("<II", *X.shape) + X.tobytes()
                           + np.ascontiguousarray(y, dtype="<i4").tobytes())
        self.p.stdin.flush()
        self._status()

    @staticmethod
    def _params(cfg: FitConfig) -> bytes:
        return struct.pack("<dBddIQ", cfg.C, LOSS_CODE[cfg.loss], cfg.bias, cfg.eps, cfg.max_iter, cfg.seed)

    def _model(self, cfg: FitConfig) -> Fitted:
        (nc,) = struct.unpack("<I", self._read(4))
        labels = np.frombuffer(self._read(4 * nc), "<i4").copy()
        nr_w, row = struct.unpack("<II", self._read(8))
        W = np.frombuffer(self._read(8 * nr_w * row), "<f8").reshape(nr_w, row).copy()
        (npb,) = struct.unpack("<I", self._read(4))
        obj = np.frombuffer(self._read(16 * npb), "<f8").reshape(npb, 2).copy()
        return Fitted(labels, W, cfg.bias, objectives=obj)

    def fit(self, cfg: FitConfig, timing: Timing = Timing()) -> Fitted:
        self.p.stdin.write(b"F" + self._params(cfg) + struct.pack(
            "<IIId", timing.warmup, timing.min_reps, timing.max_reps, timing.min_seconds))
        self.p.stdin.flush()
        self._status()
        (k,) = struct.unpack("<I", self._read(4))
        times = list(np.frombuffer(self._read(8 * k), "<f8"))
        passes, conv, newton = struct.unpack("<IBI", self._read(9))
        m = self._model(cfg)
        m.times, m.passes, m.converged = times, passes, bool(conv)
        m.info = {"newton_iters": newton}
        return m

    def incremental(self, cfg: FitConfig, n0: int, batch: int, warm: bool):
        """Trains on the first n0 rows, then adds `batch` rows at a time and
        refits (warm-started, or from scratch). Returns per-step records and
        the final model."""
        self.p.stdin.write(b"I" + self._params(cfg) + struct.pack("<IIB", n0, batch, 0 if warm else 1))
        self.p.stdin.flush()
        self._status()
        (k,) = struct.unpack("<I", self._read(4))
        steps = [struct.unpack("<dIBI", self._read(17)) for _ in range(k)]
        return steps, self._model(cfg)


def _libc_strlen():
    return ctypes.CDLL(ctypes.util.find_library("c")).strlen


class Liblinear:
    name = "liblinear"

    def __init__(self):
        from liblinear import liblinear as ll

        self.ll = ll
        self._noop = ctypes.cast(_libc_strlen(), ll.PRINT_STRING_FUN)
        self._log = []
        self._capture = ll.PRINT_STRING_FUN(lambda s: self._log.append(s.decode()))
        ll.liblinear.set_print_string_function(self._noop)
        import liblinear

        self.version = getattr(liblinear, "__version__", None)

    def close(self):
        pass

    def set_data(self, X: np.ndarray, y: np.ndarray):
        self.prob = self.ll.problem(np.asarray(y, dtype=float), np.ascontiguousarray(X))
        self.prob_bias = -1
        self.d = X.shape[1]
        self.y = y

    def _param(self, cfg: FitConfig):
        s = LOSS_CODE[cfg.loss]
        return self.ll.parameter(f"-s {s} -c {cfg.C!r} -e {cfg.eps!r} -q")

    def _train(self, param):
        return self.ll.toPyModel(self.ll.liblinear.train(self.prob, param))

    def fit(self, cfg: FitConfig, timing: Timing = Timing()) -> Fitted:
        if self.prob_bias != cfg.bias:
            self.prob.set_bias(cfg.bias)
            self.prob_bias = cfg.bias
        param = self._param(cfg)
        info = {}
        for i in range(timing.warmup):
            if i == 0:
                # First warm-up run captures LIBLINEAR's log for iteration counts.
                self._log.clear()
                self.ll.liblinear.set_print_string_function(self._capture)
                self._train(param)
                self.ll.liblinear.set_print_string_function(self._noop)
                info = parse_liblinear_log("".join(self._log))
            else:
                self._train(param)
        times, total, m = [], 0.0, None
        while len(times) < timing.min_reps or (len(times) < timing.max_reps and total < timing.min_seconds):
            t0 = time.perf_counter_ns()
            ptr = self.ll.liblinear.train(self.prob, param)
            t1 = time.perf_counter_ns()
            m = self.ll.toPyModel(ptr)
            times.append((t1 - t0) * 1e-9)
            total += times[-1]
        nr_class = m.nr_class
        labels = np.array(m.label[:nr_class], dtype=np.int32)
        nr_w = 1 if nr_class == 2 else nr_class
        w_size = m.nr_feature + (1 if m.bias >= 0 else 0)
        w = np.ctypeslib.as_array(m.w, shape=(w_size * nr_w,)).copy().reshape(w_size, nr_w).T
        # LIBLINEAR sizes the model by the largest feature index that is
        # non-zero in the training data, so trailing all-zero features are
        # missing. Lay the weights out over all d features plus the bias.
        W = np.zeros((nr_w, self.d + 1))
        W[:, : m.nr_feature] = w[:, : m.nr_feature]
        if m.bias >= 0:
            W[:, self.d] = w[:, m.nr_feature]
        f = Fitted(labels, W, cfg.bias, times=times, info=info)
        f.passes = info.get("iters_total")
        f.converged = not info.get("max_iter_hit", False) if info else None
        return f


def parse_liblinear_log(log: str) -> dict:
    iters = [int(x) for x in re.findall(r"#iter = (\d+)", log)]
    return {"iters": iters, "iters_total": sum(iters) if iters else None,
            "max_iter_hit": "reaching max number of iterations" in log,
            "newton_fallback": "Switching to use -s 2" in log}


class Libsvm:
    """LIBSVM C-SVC with a linear kernel: hinge loss, unregularized intercept,
    one-vs-one multi-class, LIBSVM's default tolerance (-e 0.001). It solves a
    slightly different problem from the other two, so it is reported for
    accuracy and time only."""

    name = "libsvm"

    def __init__(self):
        from libsvm import svm as ls
        from libsvm import svmutil

        self.ls = ls
        self.svmutil = svmutil
        self._noop = ctypes.cast(_libc_strlen(), ls.PRINT_STRING_FUN)
        ls.libsvm.svm_set_print_string_function(self._noop)

    def close(self):
        pass

    def set_data(self, X: np.ndarray, y: np.ndarray):
        self.prob = self.ls.svm_problem(np.asarray(y, dtype=float), np.ascontiguousarray(X))
        self.d = X.shape[1]

    def fit(self, cfg: FitConfig, timing: Timing = Timing()) -> Fitted:
        if cfg.loss != "hinge":
            raise ValueError("libsvm C-SVC uses the hinge loss")
        param = self.ls.svm_parameter(f"-s 0 -t 0 -c {cfg.C!r} -e 0.001 -m 200 -q")
        for _ in range(timing.warmup):
            self.ls.toPyModel(self.ls.libsvm.svm_train(self.prob, param))
        times, total, m = [], 0.0, None
        while len(times) < timing.min_reps or (len(times) < timing.max_reps and total < timing.min_seconds):
            t0 = time.perf_counter_ns()
            ptr = self.ls.libsvm.svm_train(self.prob, param)
            t1 = time.perf_counter_ns()
            m = self.ls.toPyModel(ptr)
            times.append((t1 - t0) * 1e-9)
            total += times[-1]
        model = m
        svmutil = self.svmutil

        def predict(X):
            pred, _, _ = svmutil.svm_predict([], np.ascontiguousarray(X), model, "-q")
            return np.asarray(pred, dtype=np.int32)

        f = Fitted(np.array(model.get_labels(), dtype=np.int32), None, cfg.bias, times=times, _predict=predict)
        f.info = {"n_sv": model.get_nr_sv()}
        return f


def make(name: str):
    return {"femtocut": Femtocut, "liblinear": Liblinear, "libsvm": Libsvm}[name]()
