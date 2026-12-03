"""Classification metrics and SVM objective values, computed identically for
every implementation."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score


def classification(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }


def subproblem_signs(labels: np.ndarray, y: np.ndarray) -> list[np.ndarray]:
    """+1/-1 targets of each binary subproblem, in weight-vector order."""
    if len(labels) == 2:
        return [np.where(y == labels[0], 1.0, -1.0)]
    return [np.where(y == l, 1.0, -1.0) for l in labels]


def primal_objectives(W: np.ndarray, labels: np.ndarray, X: np.ndarray, y: np.ndarray, C: float,
                      loss: str, bias: float) -> np.ndarray:
    """1/2 |w|^2 + C sum loss_i for each binary subproblem. The bias weight is
    part of w (it is regularized, as in LIBLINEAR)."""
    Xb = np.hstack([X, np.full((X.shape[0], 1), bias)]) if bias >= 0 else X
    out = []
    for w, s in zip(W, subproblem_signs(labels, y)):
        w = w if bias >= 0 else w[:-1]
        m = np.maximum(0.0, 1.0 - s * (Xb @ w))
        l = m.sum() if loss == "hinge" else (m * m).sum()
        out.append(0.5 * float(w @ w) + C * float(l))
    return np.array(out)
