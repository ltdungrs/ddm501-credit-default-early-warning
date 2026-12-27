"""Unit tests: features and drift."""

import numpy as np
import pytest

from credit.drift import assign, make_reference, psi
from credit.features import DELAY_FEATURES, FEATURES, PROTECTED, RAW_COLUMNS, build_features

ROW = [100_000, 2, 1, 0, -1, -2, 0, 50_000, 40_000, 30_000, 20_000, 10_000, 0, 10_000, 5_000, 0, 0, 0, 5_000]


def feature(name, row=None):
    return build_features(np.array([row or ROW]))[0, FEATURES.index(name)]


def test_status_is_split_into_late_and_not_late():
    assert [feature(f"late_{m}") for m in range(1, 7)] == [2, 1, 0, 0, 0, 0]
    assert [feature(f"status_{m}") for m in range(1, 7)] == [0, 0, 0, -1, -2, 0]


def test_engineered_values_by_hand():
    assert feature("late_max") == 2 and feature("late_months") == 2
    assert feature("usage_1") == pytest.approx(0.5)
    assert feature("usage_mean") == pytest.approx(0.25)
    assert feature("bill_trend") == pytest.approx(0.5)
    # September payment 10,000 against the August bill of 40,000
    assert feature("paid_share") == pytest.approx(0.25)
    assert feature("paid_total") == pytest.approx(0.2)


@pytest.mark.parametrize("bill, paid, share", [(0, 0, 1), (-500, 0, 1), (100, 500, 1), (100, 0, 0)])
def test_paid_share_edge_cases(bill, paid, share):
    row = list(ROW)
    row[RAW_COLUMNS.index("BILL_AMT2")], row[RAW_COLUMNS.index("PAY_AMT1")] = bill, paid
    assert feature("paid_share", row) == share


def test_no_protected_attribute_is_an_input():
    assert not set(RAW_COLUMNS) & set(PROTECTED)
    assert not {f.lower() for f in FEATURES} & {p.lower() for p in PROTECTED}


def test_every_delay_feature_exists():
    assert set(FEATURES) >= DELAY_FEATURES


def test_wrong_shape_is_refused():
    with pytest.raises(ValueError):
        build_features(np.zeros((2, 5)))


def test_psi_is_zero_for_the_same_shares_and_grows_with_shift():
    rng = np.random.default_rng(0)
    reference = make_reference(rng.normal(size=20_000))
    count = lambda v: np.bincount(assign(v, reference["edges"]), minlength=10)
    same, small, large = (psi(reference["share"], count(rng.normal(m, 1, 5000))) for m in (0, 0.3, 1))
    assert same < 0.01 < small < 0.2 < large


def test_psi_by_hand_and_with_empty_bin():
    assert psi([0.5, 0.5], [90, 10]) == pytest.approx(0.4 * np.log(1.8) - 0.4 * np.log(0.2))
    assert np.isfinite(psi([0.5, 0.5], [100, 0]))


def test_discrete_feature_gets_one_bin_per_value():
    reference = make_reference(np.repeat([0, 1, 2], [70, 20, 10]))
    assert reference["share"] == [0.7, 0.2, 0.1]
