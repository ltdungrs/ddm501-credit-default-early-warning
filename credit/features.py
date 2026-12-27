"""Turn a raw customer record into model features. Used by training and by the API."""

import numpy as np

MONTHS = 6
# Months are counted backwards: 1 = September 2005 (latest), 6 = April 2005
RAW_COLUMNS = (
    ["LIMIT_BAL"]
    + ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    + [f"BILL_AMT{m}" for m in range(1, 7)]
    + [f"PAY_AMT{m}" for m in range(1, 7)]
)
# Kept out of the model. Used only to audit it.
PROTECTED = ["SEX", "AGE", "EDUCATION", "MARRIAGE"]

_M = range(1, MONTHS + 1)
BASIC = (
    ["limit"]
    + [f"late_{m}" for m in _M]
    + [f"status_{m}" for m in _M]
    + [f"bill_{m}" for m in _M]
    + [f"paid_{m}" for m in _M]
)
ENGINEERED = ["late_max", "late_months", "usage_1", "usage_mean", "bill_trend", "paid_share", "paid_total"]
FEATURES = BASIC + ENGINEERED
# Risk may not fall when one of these rises (used by the monotone variant)
DELAY_FEATURES = {f"late_{m}" for m in _M} | {"late_max", "late_months"}


def build_features(raw: np.ndarray) -> np.ndarray:
    """
    Build the feature matrix.

    Args:
        raw: array of shape (n, 19) in the order of RAW_COLUMNS

    Returns:
        array of shape (n, len(FEATURES)) in the order of FEATURES
    """
    raw = np.asarray(raw, dtype=float)
    if raw.ndim != 2 or raw.shape[1] != len(RAW_COLUMNS):
        raise ValueError(f"expected {len(RAW_COLUMNS)} columns, got shape {raw.shape}")
    limit, status, bill, paid = raw[:, :1], raw[:, 1:7], raw[:, 7:13], raw[:, 13:19]

    # One raw code mixes two things: how late (1..9) and how the card was used when not late
    # (-1 paid duly; -2 and 0 are not documented by the source). Split them.
    late = np.maximum(status, 0)
    not_late = np.minimum(status, 0)

    usage = bill / limit
    # The payment made in month m settles the bill of the month before (m + 1)
    due, settled = bill[:, 1], paid[:, 0]
    paid_share = np.where(due > 0, np.clip(settled / np.where(due > 0, due, 1), 0, 1), 1.0)
    engineered = np.column_stack([
        late.max(axis=1),
        (late > 0).sum(axis=1),
        usage[:, 0],
        usage.mean(axis=1),
        usage[:, 0] - usage[:, 5],
        paid_share,
        paid.sum(axis=1) / limit[:, 0],
    ])
    return np.hstack([limit, late, not_late, bill, paid, engineered])
