"""Release gate: a model that fails any blocking check is registered as failed and cannot be promoted."""

import time

import numpy as np

from credit.features import RAW_COLUMNS
from credit.model import CreditModel

LIMITS = {
    "roc_auc_min": 0.75, "pr_auc_gain_over_logistic_min": 0.01, "brier_max": 0.15, "ece_max": 0.03,
    "recall_gap_sex_max": 0.05, "wrong_direction_share_max": 0.05, "p95_ms_max": 20.0,
}
RECALL_GAP_WARNING = 0.10


def wrong_direction_share(model: CreditModel, raw: np.ndarray) -> float:
    """Share of customers whose risk falls by more than 0.01 when the latest delay grows by one month."""
    worse = raw.copy()
    column = RAW_COLUMNS.index("PAY_0")
    worse[:, column] = np.clip(np.maximum(worse[:, column], 0) + 1, 1, 9)
    return float(np.mean(model.predict(worse) < model.predict(raw) - 0.01))


def p95_ms(model: CreditModel, raw: np.ndarray, calls: int = 300) -> float:
    """95th percentile of the time for one prediction."""
    times = []
    for i in range(calls):
        start = time.perf_counter()
        model.predict(raw[i % len(raw)][None])
        times.append(1000 * (time.perf_counter() - start))
    return float(np.percentile(times, 95))


def check(quality: dict, logistic: dict, gaps: dict, model: CreditModel, raw: np.ndarray) -> dict:
    """Run every check. The quality numbers come from development data the model was not trained on."""
    wrong, speed = wrong_direction_share(model, raw[:2000]), p95_ms(model, raw)
    gain = quality["pr_auc"] - logistic["pr_auc"]
    checks = {
        "ROC-AUC": (quality["roc_auc"], quality["roc_auc"] >= LIMITS["roc_auc_min"]),
        "PR-AUC gain over logistic": (gain, gain >= LIMITS["pr_auc_gain_over_logistic_min"]),
        "Brier score": (quality["brier"], quality["brier"] <= LIMITS["brier_max"]),
        "Calibration error": (quality["ece"], quality["ece"] <= LIMITS["ece_max"]),
        "Recall gap between sexes": (gaps["sex"], gaps["sex"] <= LIMITS["recall_gap_sex_max"]),
        "Risk falls when delay grows": (wrong, wrong <= LIMITS["wrong_direction_share_max"]),
        "Same input, same output": (0.0, bool(np.array_equal(model.predict(raw[:200]), model.predict(raw[:200])))),
        "p95 of one prediction, ms": (speed, speed <= LIMITS["p95_ms_max"]),
    }
    return {
        "passed": all(bool(ok) for _, ok in checks.values()),
        "checks": {name: {"value": round(float(v), 4), "passed": bool(ok)} for name, (v, ok) in checks.items()},
        "warnings": [f"recall gap by {k} is {v:.3f}" for k, v in gaps.items() if k != "sex" and v > RECALL_GAP_WARNING],
    }
