"""Evaluation metrics and validation threshold tuning for imbalanced AML detection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def find_optimal_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Find the probability threshold on Validation that maximizes minority-class F1."""
    if np.sum(y_true > 0.5) == 0:
        return 0.5
    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    p = precision[:-1]
    r = recall[:-1]
    denom = np.maximum(p + r, 1e-12)
    f1 = 2.0 * p * r / denom
    best_idx = int(np.argmax(f1))
    return float(thresholds[best_idx])


def recall_at_top_fraction(y_true: np.ndarray, y_prob: np.ndarray, frac: float) -> float:
    """Compute recall within the top `frac` highest-risk flagged transactions."""
    n_pos = int(np.sum(y_true > 0.5))
    if n_pos == 0:
        return 0.0
    k = max(1, int(round(len(y_true) * frac)))
    top_idx = np.argpartition(y_prob, -k)[-k:]
    return float(np.sum(y_true[top_idx] > 0.5) / n_pos)


def compute_binary_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float | None = None,
) -> dict[str, float]:
    """Compute minority-class F1, PR-AUC, ROC-AUC, precision, recall, and Recall@K%."""
    y_bin = (y_true > 0.5).astype(np.int32)
    if threshold is None:
        threshold = find_optimal_f1_threshold(y_bin, y_prob)

    y_pred = (y_prob >= threshold).astype(np.int32)
    has_pos = np.sum(y_bin) > 0 and np.sum(y_bin) < len(y_bin)

    pr_auc = float(average_precision_score(y_bin, y_prob)) if np.sum(y_bin) > 0 else 0.0
    roc_auc = float(roc_auc_score(y_bin, y_prob)) if has_pos else 0.5

    return {
        "minority_f1": float(f1_score(y_bin, y_pred, zero_division=0)),
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "precision": float(precision_score(y_bin, y_pred, zero_division=0)),
        "recall": float(recall_score(y_bin, y_pred, zero_division=0)),
        "recall_at_0_5pct": recall_at_top_fraction(y_bin, y_prob, 0.005),
        "recall_at_1pct": recall_at_top_fraction(y_bin, y_prob, 0.01),
        "best_threshold": float(threshold),
    }

