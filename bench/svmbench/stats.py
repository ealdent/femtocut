"""Statistics for comparing methods evaluated on the same resampled splits."""

from __future__ import annotations

import math

import numpy as np
from scipy import stats as st


def corrected_repeated_cv_ttest(diffs: np.ndarray, n_train: float, n_test: float, alpha: float = 0.05) -> dict:
    """Corrected repeated k-fold CV t-test (Nadeau & Bengio 2003; Bouckaert &
    Frank 2004). `diffs` holds one paired score difference per (repeat, fold).

    The usual paired t-test treats the k*r differences as independent, but the
    training sets overlap, which makes it badly anti-conservative. The
    correction inflates the variance by (1/(k r) + n_test/n_train) instead of
    1/(k r).
    """
    diffs = np.asarray(diffs, dtype=float)
    m = len(diffs)
    mean = float(diffs.mean())
    var = float(diffs.var(ddof=1)) if m > 1 else 0.0
    if var == 0.0:
        return {"mean": mean, "ci_low": mean, "ci_high": mean, "t": None, "p": 1.0 if mean == 0 else 0.0, "df": m - 1}
    se = math.sqrt((1.0 / m + n_test / n_train) * var)
    t = mean / se
    df = m - 1
    p = float(2 * st.t.sf(abs(t), df))
    h = float(st.t.ppf(1 - alpha / 2, df)) * se
    return {"mean": mean, "ci_low": mean - h, "ci_high": mean + h, "t": t, "p": p, "df": df}


def geomean(x) -> float:
    x = np.asarray(x, dtype=float)
    return float(np.exp(np.log(x).mean()))


def cluster_bootstrap_geomean(ratios: np.ndarray, clusters: np.ndarray, n_boot: int = 2000, seed: int = 0,
                              alpha: float = 0.05) -> tuple[float, float, float]:
    """Geometric mean of `ratios` with a percentile CI from resampling whole
    clusters (e.g. outer folds), since ratios within a cluster share data."""
    ratios = np.asarray(ratios, dtype=float)
    logs = np.log(ratios)
    ids, inv = np.unique(clusters, return_inverse=True)
    sums = np.bincount(inv, weights=logs)
    counts = np.bincount(inv)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(n_boot, len(ids)))
    boot = np.exp(sums[draws].sum(axis=1) / counts[draws].sum(axis=1))
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    return float(np.exp(logs.mean())), float(lo), float(hi)


def mcnemar_exact(a_correct: np.ndarray, b_correct: np.ndarray) -> dict:
    """Exact McNemar test on paired correctness (pooled over test folds of one
    repetition, where every row is tested exactly once)."""
    b = int(np.sum(a_correct & ~b_correct))
    c = int(np.sum(~a_correct & b_correct))
    n = b + c
    p = 1.0 if n == 0 else float(min(1.0, 2 * st.binom.cdf(min(b, c), n, 0.5)))
    return {"a_only": b, "b_only": c, "p": p}
