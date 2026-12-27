"""Made-up customers and a small model trained on them, so the tests need neither the dataset nor a network."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from credit.features import RAW_COLUMNS
from credit.quality import COLUMNS, LABEL
from pipeline.run import CONFIG_FILE, write_release

KEY = {"X-API-Key": "test-key"}


def make_customers(n: int = 3000, seed: int = 0) -> pd.DataFrame:
    """Random records with the columns and codes of the real file. Late customers default more often."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({"ID": np.arange(1, n + 1), "LIMIT_BAL": rng.integers(1, 50, n) * 10_000})
    late = rng.random(n) < 0.25
    for column in RAW_COLUMNS[1:7]:
        df[column] = np.where(late, rng.choice([0, 1, 2, 3], n), rng.choice([-2, -1, 0], n))
    for month in range(1, 7):
        df[f"BILL_AMT{month}"] = (df["LIMIT_BAL"] * rng.uniform(-0.05, 1, n)).round()
        df[f"PAY_AMT{month}"] = (df["LIMIT_BAL"] * rng.uniform(0, 0.2, n)).round()
    df["SEX"], df["AGE"] = rng.integers(1, 3, n), rng.integers(21, 75, n)
    df["EDUCATION"], df["MARRIAGE"] = rng.integers(0, 7, n), rng.integers(0, 4, n)
    df[LABEL] = (rng.random(n) < np.where(df["PAY_0"] > 0, 0.70, 0.12)).astype(int)
    return df[COLUMNS]


@pytest.fixture(scope="session")
def customers():
    return make_customers()


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory, customers):
    """A models folder with one released version, laid out as pipeline.tracking.promote does."""
    root = tmp_path_factory.mktemp("models")
    (root / "v1").mkdir()
    write_release(root / "v1", customers, json.loads(CONFIG_FILE.read_text()) | {"trees": 40})
    (root / "CURRENT").write_text("v1")
    return root


@pytest.fixture
def client(models_dir, monkeypatch):
    """The API with the small model. "with" matters: without it the model is never loaded."""
    from app.main import app
    monkeypatch.setenv("MODEL_DIR", str(models_dir))
    monkeypatch.setenv("API_KEY", KEY["X-API-Key"])
    with TestClient(app, raise_server_exceptions=False) as c:
        yield c


@pytest.fixture
def client_without_model(tmp_path, monkeypatch):
    """The API started with an empty models folder."""
    from app.main import app
    monkeypatch.setenv("MODEL_DIR", str(tmp_path))
    monkeypatch.setenv("API_KEY", KEY["X-API-Key"])
    with TestClient(app) as c:
        yield c
