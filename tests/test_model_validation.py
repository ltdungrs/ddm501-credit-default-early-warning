"""Model validation tests: run on the small model, and on the released model when there is one."""

from pathlib import Path

import numpy as np
import pytest

from credit.features import FEATURES, RAW_COLUMNS, build_features
from credit.model import CreditModel, family_of
from credit.quality import LABEL
from pipeline import gate, ingest
from pipeline.learners import fit_lgbm

RELEASED = Path(__file__).resolve().parent.parent / "models"


@pytest.fixture(params=["small", pytest.param("released", marks=[pytest.mark.real, pytest.mark.skipif(
    not (RELEASED / "CURRENT").exists(), reason="no released model")])])
def model(request, models_dir):
    root = models_dir if request.param == "small" else RELEASED
    return CreditModel(root / (root / "CURRENT").read_text().strip())


@pytest.fixture
def raw(customers):
    return ingest.raw_matrix(customers)


def test_probabilities_are_valid_and_repeatable(model, raw):
    p = model.predict(raw)
    assert ((p >= 0) & (p <= 1)).all() and p.std() > 0.01
    assert np.array_equal(p, model.predict(raw))


def test_one_row_equals_the_same_row_in_a_batch(model, raw):
    assert model.predict(raw[7][None])[0] == model.predict(raw)[7]


def test_longer_delay_rarely_lowers_risk(model, raw):
    # The released model has no hard constraint: the experiments rejected it (results/selection.json)
    assert gate.wrong_direction_share(model, raw) <= gate.LIMITS["wrong_direction_share_max"]


def test_monotone_option_forbids_lower_risk_for_longer_delay(customers, raw):
    config = {"num_leaves": 15, "trees": 40, "min_data_in_leaf": 50, "monotone": True}
    booster = fit_lgbm(build_features(raw), customers[LABEL].to_numpy(), config, seed=0)
    column = RAW_COLUMNS.index("PAY_0")
    for months in range(1, 9):
        shorter, longer = raw[:300].copy(), raw[:300].copy()
        shorter[:, column], longer[:, column] = months, months + 1
        assert (booster.predict(build_features(longer)) >= booster.predict(build_features(shorter)) - 1e-12).all()


def test_explanation_adds_up_to_the_prediction(model, raw):
    for row in raw[:20]:
        base, families = model.explain(row[None])
        log_odds = base + sum(families.values())
        assert 1 / (1 + np.exp(-log_odds)) == pytest.approx(model.predict(row[None])[0])


def test_explanation_matches_the_shap_library(model, raw):
    import shap

    values = shap.TreeExplainer(model.booster).shap_values(build_features(raw[:5]))
    for row, expected in zip(raw[:5], values, strict=True):
        _, families = model.explain(row[None])
        for family, value in families.items():
            assert value == pytest.approx(sum(v for f, v in zip(FEATURES, expected, strict=True) if family_of(f) == family), abs=1e-6)


def test_fast_enough(model, raw):
    assert gate.p95_ms(model, raw) <= gate.LIMITS["p95_ms_max"]


@pytest.mark.real
@pytest.mark.skipif(not (RELEASED / "CURRENT").exists(), reason="no released model")
def test_released_model_passed_the_gate():
    card = CreditModel(RELEASED / (RELEASED / "CURRENT").read_text().strip()).card
    assert card["gate"]["passed"] and all(c["passed"] for c in card["gate"]["checks"].values())
