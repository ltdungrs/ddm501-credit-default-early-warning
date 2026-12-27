"""Population stability index (PSI): how far recent data has moved from the development data."""

import numpy as np

# Features watched online. Protected attributes never reach the service, so they cannot be here.
WATCHED = ["limit", "late_1", "status_1", "usage_1", "bill_1", "paid_1", "paid_share"]
SCORE = "score"
BINS = 10


def make_reference(values: np.ndarray, bins: int = BINS) -> dict:
    """Bin edges and shares of the reference data. Discrete features get one bin per value."""
    values = np.asarray(values, dtype=float)
    distinct = np.unique(values)
    if len(distinct) <= bins:
        edges = (distinct[1:] + distinct[:-1]) / 2
    else:
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)[1:-1]))
    counts = np.bincount(assign(values, edges), minlength=len(edges) + 1)
    return {"edges": edges.tolist(), "share": (counts / counts.sum()).tolist()}


def assign(values: np.ndarray, edges) -> np.ndarray:
    """Bin number of every value."""
    return np.searchsorted(np.asarray(edges, dtype=float), values, side="left")


def psi(expected, counts) -> float:
    """PSI between reference shares and observed counts. Half a row is added to empty bins."""
    expected, counts = np.asarray(expected, dtype=float), np.asarray(counts, dtype=float)
    n = counts.sum()
    if n == 0:
        return 0.0
    actual = np.maximum(counts, 0.5) / n
    expected = np.maximum(expected, 0.5 / n)
    return float(np.sum((actual - expected) * np.log(actual / expected)))
