"""Unit tests: measures, groups, weights, release files."""

import json

import numpy as np
import pytest

from credit.features import FEATURES
from credit.model import CARD_FILE, MODEL_FILE, CreditModel, family_of
from credit.quality import LABEL
from pipeline import gate, ingest
from pipeline.groups import make_groups, recall_gap
from pipeline.learners import reweigh
from pipeline.metrics import THRESHOLDS, cost_curve, cost_per_1000, decision, ece, quality

Y = np.array([1, 1, 0, 0, 0])


def test_cost_by_hand():
    flagged = np.array([True, False, True, False, False])
    # one missed defaulter (5) and one unnecessary review (1) among five customers
    assert cost_per_1000(Y, flagged) == pytest.approx(1200)


def test_cost_curve_extremes():
    curve = cost_curve(Y, np.array([0.5] * 5))
    assert curve[0] == pytest.approx(600) and curve[-1] == pytest.approx(2000)
    assert len(curve) == len(THRESHOLDS)


def test_decision_by_hand():
    d = decision(Y, np.array([True, False, True, False, False]))
    assert (d["recall"], d["precision"], d["review_rate"]) == (0.5, 0.5, 0.4)
    assert d["false_alarm"] == pytest.approx(1 / 3)


def test_quality_of_a_perfect_ranking():
    q = quality(Y, np.array([0.9, 0.8, 0.1, 0.2, 0.3]))
    assert q["roc_auc"] == q["pr_auc"] == q["f1_best"] == 1 and q["cost_best"] == 0


def test_ece_detects_overconfidence():
    y = np.random.default_rng(0).random(20_000) < 0.3
    assert ece(y, np.full(20_000, 0.3)) < 0.02
    assert ece(y, np.full(20_000, 0.6)) == pytest.approx(0.3, abs=0.01)


def test_recall_gap_ignores_small_groups():
    y = np.ones(2100, dtype=int)
    group = np.repeat(["a", "b", "tiny"], [1000, 1000, 100])
    flagged = np.concatenate([np.ones(1000), np.repeat([1, 0], 500), np.zeros(100)])
    assert recall_gap(y, flagged, group) == pytest.approx(0.5)


def test_reweighing_makes_group_and_label_independent():
    rng = np.random.default_rng(0)
    group = rng.choice(["a", "b"], 5000)
    y = (rng.random(5000) < np.where(group == "a", 0.4, 0.1)).astype(int)
    w = reweigh(y, group)
    rates = [np.average(y[group == g], weights=w[group == g]) for g in ("a", "b")]
    assert rates[0] == pytest.approx(rates[1])


def test_groups_cover_every_code(customers):
    groups = make_groups(customers)
    assert not groups.isna().any().any()
    assert set(groups.loc[customers.EDUCATION.isin([0, 4, 5, 6]), "education"]) == {"other"}
    assert set(groups.loc[customers.AGE == 29, "age"]) == {"21-29"} and set(groups.loc[customers.AGE == 50, "age"]) == {"50+"}


def test_split_is_repeatable_stratified_and_disjoint(customers):
    repeated = customers.iloc[:20].assign(ID=lambda d: d.ID + 100_000)
    data = __import__("pandas").concat([customers, repeated])
    dev, test = ingest.split(data)
    assert len(dev) + len(test) == len(customers)
    assert not set(dev.ID) & set(test.ID)
    assert dev[LABEL].mean() == pytest.approx(test[LABEL].mean(), abs=0.005)
    assert list(ingest.split(data)[1].ID) == list(test.ID)


def test_every_feature_has_a_family():
    assert all(family_of(f) for f in FEATURES)


def test_changed_model_file_is_refused(models_dir, tmp_path):
    for name in (MODEL_FILE, CARD_FILE):
        (tmp_path / name).write_bytes((models_dir / "v1" / name).read_bytes())
    CreditModel(tmp_path)
    with open(tmp_path / MODEL_FILE, "ab") as f:
        f.write(b"\n")
    with pytest.raises(ValueError, match="hash"):
        CreditModel(tmp_path)


def test_other_feature_list_is_refused(models_dir, tmp_path):
    (tmp_path / MODEL_FILE).write_bytes((models_dir / "v1" / MODEL_FILE).read_bytes())
    card = json.loads((models_dir / "v1" / CARD_FILE).read_text())
    (tmp_path / CARD_FILE).write_text(json.dumps(card | {"features": card["features"][::-1]}))
    with pytest.raises(ValueError, match="feature"):
        CreditModel(tmp_path)


def test_gate_blocks_a_weak_model(models_dir, customers):
    model, raw = CreditModel(models_dir / "v1"), ingest.raw_matrix(customers)
    good = {"roc_auc": 0.8, "pr_auc": 0.6, "brier": 0.12, "ece": 0.01}
    gaps = {"sex": 0.01, "age": 0.2}
    accepted = gate.check(good, {"pr_auc": 0.5}, gaps, model, raw)
    assert accepted["passed"] and len(accepted["warnings"]) == 1
    for bad in ({"roc_auc": 0.7}, {"pr_auc": 0.505}, {"brier": 0.2}, {"ece": 0.05}):
        assert not gate.check(good | bad, {"pr_auc": 0.5}, gaps, model, raw)["passed"]
    assert not gate.check(good, {"pr_auc": 0.5}, {"sex": 0.06}, model, raw)["passed"]
