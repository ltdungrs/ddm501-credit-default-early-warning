"""Integration test: the whole pipeline against a throw-away MLflow store, with made-up customers."""

import json
import sys

import mlflow
import pytest

from credit.model import CreditModel
from pipeline import gate, ingest, run, tracking


@pytest.fixture(scope="module")
def store(tmp_path_factory):
    """One database for the module: creating its tables takes longer than the tests."""
    mlflow.set_tracking_uri(f"sqlite:///{(tmp_path_factory.mktemp('mlflow') / 'mlflow.db').as_posix()}")
    yield
    mlflow.set_tracking_uri(None)


@pytest.fixture
def workspace(store, tmp_path, monkeypatch, customers):
    monkeypatch.setattr(tracking, "EXPERIMENT", tmp_path.name)
    monkeypatch.setattr(tracking, "MODEL_NAME", tmp_path.name)
    mlflow.create_experiment(tmp_path.name, (tmp_path / "artifacts").as_uri())
    monkeypatch.setattr(tracking, "MODELS", tmp_path)
    monkeypatch.setattr(ingest, "load", lambda: customers)
    # Made-up data is easy for logistic regression, so the comparison with it is switched off here
    monkeypatch.setitem(gate.LIMITS, "pr_auc_gain_over_logistic_min", -1)
    monkeypatch.setitem(gate.LIMITS, "roc_auc_min", 0.6)
    monkeypatch.setitem(gate.LIMITS, "ece_max", 0.1)
    monkeypatch.setitem(gate.LIMITS, "recall_gap_sex_max", 0.2)
    return tmp_path


def start(monkeypatch, *arguments) -> int:
    monkeypatch.setattr(sys, "argv", ["run", *arguments])
    return run.main()


def served(folder) -> str:
    return CreditModel(folder / (folder / "CURRENT").read_text()).version


def test_release_refusal_and_rollback(workspace, monkeypatch):
    assert start(monkeypatch) == 0 and served(workspace) == "1"
    assert start(monkeypatch) == 0 and served(workspace) == "2"

    # A useless model is registered for the record but never served
    assert start(monkeypatch, "--shuffle-labels") == 1 and served(workspace) == "2"
    with pytest.raises(SystemExit, match="gate"):
        tracking.promote("3")
    assert served(workspace) == "2"

    tracking.promote("1")
    assert served(workspace) == "1"
    champion = mlflow.MlflowClient().get_model_version_by_alias(tracking.MODEL_NAME, tracking.CHAMPION)
    assert str(champion.version) == "1"


def test_bad_data_stops_the_pipeline(workspace, monkeypatch, customers):
    monkeypatch.setattr(ingest, "load", lambda: customers.assign(AGE=5))
    assert start(monkeypatch) == 1
    assert not (workspace / "CURRENT").exists()


def test_card_describes_the_release(workspace, monkeypatch):
    config = json.loads(run.CONFIG_FILE.read_text())
    start(monkeypatch)
    card = json.loads((workspace / "v1" / "release.json").read_text())
    assert card["config"] == config and card["threshold"] == config["threshold"] and card["gate"]["passed"]
