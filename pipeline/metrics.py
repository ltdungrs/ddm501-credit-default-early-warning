"""Quality, cost and fairness measures."""

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, precision_recall_curve, roc_auc_score

COST_MISS, COST_REVIEW = 5, 1
THRESHOLDS = np.round(np.arange(0.01, 1.0, 0.01), 2)


def ece(y, p, bins: int = 10) -> float:
    """Expected calibration error: average gap between predicted and observed rate over equal-size bins."""
    parts = np.array_split(np.argsort(p, kind="stable"), bins)
    return float(sum(len(i) / len(p) * abs(p[i].mean() - y[i].mean()) for i in parts if len(i)))


def cost_per_1000(y, flagged, miss: float = COST_MISS, review: float = COST_REVIEW) -> float:
    """Cost units per 1,000 customers: missed defaulters plus unnecessary reviews."""
    return float(1000 * (miss * np.mean((y == 1) & ~flagged) + review * np.mean((y == 0) & flagged)))


def cost_curve(y, p, miss: float = COST_MISS) -> np.ndarray:
    """Cost per 1,000 customers at every threshold."""
    return np.array([cost_per_1000(y, p >= t, miss) for t in THRESHOLDS])


def quality(y, p) -> dict:
    """Threshold-free measures plus F1."""
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    precision, recall, _ = precision_recall_curve(y, p)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    hit = p >= 0.5
    true_positive = np.sum(hit & (y == 1))
    clipped = np.clip(p, 1e-6, 1 - 1e-6)
    return {
        "pr_auc": average_precision_score(y, p),
        "roc_auc": roc_auc_score(y, p),
        "brier": brier_score_loss(y, clipped),
        "log_loss": log_loss(y, clipped),
        "ece": ece(y, p),
        "f1_at_050": float(2 * true_positive / max(hit.sum() + y.sum(), 1)),
        "f1_best": float(f1.max()),
        "cost_best": float(cost_curve(y, p).min()),
    }


def decision(y, flagged) -> dict:
    """Measures of a yes/no decision."""
    y, flagged = np.asarray(y), np.asarray(flagged, dtype=bool)
    recall = flagged[y == 1].mean() if (y == 1).any() else np.nan
    precision = y[flagged].mean() if flagged.any() else np.nan
    return {
        "review_rate": float(flagged.mean()),
        "recall": float(recall),
        "false_alarm": float(flagged[y == 0].mean()) if (y == 0).any() else np.nan,
        "precision": float(precision),
        "f1": float(2 * precision * recall / (precision + recall)) if precision + recall > 0 else 0.0,
        "cost_per_1000": cost_per_1000(y, flagged),
    }
