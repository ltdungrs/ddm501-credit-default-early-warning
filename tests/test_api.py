"""Integration tests of the REST API."""

import logging

import pytest

import app.main as main
from app.monitoring import DriftWindow
from app.schemas import EXAMPLE
from tests.conftest import KEY

GOOD = {**EXAMPLE, "repay_status": [-1] * 6, "bill_amt": [100] * 6, "pay_amt": [100] * 6, "limit_bal": 500000}


def test_health_and_ready(client):
    assert client.get("/health").json() == {"status": "alive"}
    ready = client.get("/ready")
    assert ready.status_code == 200 and ready.json()["status"] == "ready"


def test_refusal_names_the_field_but_does_not_repeat_the_value(client):
    answer = client.post("/predict", json=EXAMPLE | {"limit_bal": -123457}, headers=KEY)
    assert answer.json()["detail"][0]["loc"] == ["body", "limit_bal"] and "123457" not in answer.text


def test_predict(client):
    answer = client.post("/predict", json=EXAMPLE, headers=KEY)
    body = answer.json()
    assert answer.status_code == 200
    assert set(body) == {"probability", "decision", "threshold", "model_version"}
    assert body["decision"] == ("review" if body["probability"] >= body["threshold"] else "no_review")
    assert client.post("/predict", json=EXAMPLE, headers=KEY).json() == body


def test_late_customer_is_riskier_than_punctual_one(client):
    late, good = (client.post("/predict", json=c, headers=KEY).json() for c in (EXAMPLE, GOOD))
    assert late["probability"] > good["probability"]
    assert (late["decision"], good["decision"]) == ("review", "no_review")


def test_batch_keeps_order_and_matches_single(client):
    batch = client.post("/predict/batch", json={"customers": [EXAMPLE, GOOD]}, headers=KEY).json()["predictions"]
    assert batch == [client.post("/predict", json=c, headers=KEY).json() for c in (EXAMPLE, GOOD)]


def test_explain_agrees_with_predict(client):
    single = client.post("/predict", json=EXAMPLE, headers=KEY).json()
    explained = client.post("/explain", json=EXAMPLE, headers=KEY).json()
    assert explained["probability"] == single["probability"]
    sizes = [abs(r["contribution"]) for r in explained["reasons"]]
    assert sizes == sorted(sizes, reverse=True) and explained["reasons"][0]["name"] == "late payments"


@pytest.mark.parametrize("change", [
    {"limit_bal": 0}, {"limit_bal": -1}, {"limit_bal": "abc"}, {"limit_bal": None},
    {"repay_status": [0] * 5}, {"repay_status": [0] * 7}, {"repay_status": [10] + [0] * 5}, {"repay_status": [-3] + [0] * 5},
    {"repay_status": [0.5] + [0] * 5}, {"pay_amt": [-1] + [0] * 5}, {"bill_amt": [1e12] + [0] * 5}, {"bill_amt": []},
    {"sex": 1}, {"age": 30}, {"unknown": 1},
])
def test_invalid_customer_is_refused(client, change):
    assert client.post("/predict", json=EXAMPLE | change, headers=KEY).status_code == 422


@pytest.mark.parametrize("missing", list(EXAMPLE))
def test_missing_field_is_refused(client, missing):
    assert client.post("/predict", json={k: v for k, v in EXAMPLE.items() if k != missing}, headers=KEY).status_code == 422


@pytest.mark.parametrize("body", ["{not json", '{"limit_bal": NaN}', ""])
def test_broken_json_is_refused(client, body):
    assert client.post("/predict", content=body, headers=KEY | {"Content-Type": "application/json"}).status_code == 422


@pytest.mark.parametrize("size, status", [(0, 422), (1, 200), (1000, 200), (1001, 422)])
def test_batch_size_limits(client, size, status):
    assert client.post("/predict/batch", json={"customers": [EXAMPLE] * size}, headers=KEY).status_code == status


def test_one_bad_record_refuses_the_batch(client):
    assert client.post("/predict/batch", json={"customers": [EXAMPLE, {}]}, headers=KEY).status_code == 422


@pytest.mark.parametrize("path", ["/predict", "/predict/batch", "/explain"])
@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": ""}])
def test_key_is_required(client, path, headers):
    assert client.post(path, json=EXAMPLE, headers=headers).status_code == 401


def test_without_model(client_without_model):
    c = client_without_model
    assert c.get("/health").status_code == 200
    assert c.get("/ready").status_code == 503 and c.get("/ready").json()["status"] == "no_model"
    assert c.post("/predict", json=EXAMPLE, headers=KEY).status_code == 503
    assert c.get("/model/info").status_code == 503
    assert "model_loaded 0.0" in c.get("/metrics").text


def test_internal_error_hides_details(client, monkeypatch, caplog):
    def boom(*_):
        raise ValueError("secret 48000")
    monkeypatch.setattr(main.app.state.model, "score", boom)
    answer = client.post("/predict", json=EXAMPLE, headers=KEY)
    assert answer.status_code == 500 and answer.json() == {"detail": "Prediction failed"}
    assert "ValueError" in caplog.text and "48000" not in caplog.text


def test_customer_values_never_reach_the_log(client, caplog):
    with caplog.at_level(logging.DEBUG):
        client.post("/predict", json=EXAMPLE | {"limit_bal": 123457}, headers=KEY)
        client.post("/explain", json=EXAMPLE | {"limit_bal": 123457}, headers=KEY)
    assert "123457" not in caplog.text


def test_metrics_count_requests_and_decisions(client):
    def value(line):
        return next((float(x.split()[-1]) for x in client.get("/metrics").text.splitlines() if x.startswith(line)), 0.0)
    ok, reviews = 'http_requests_total{method="POST",path="/predict",status="200"}', 'predictions_total{decision="review"}'
    before = value(ok), value(reviews)
    client.post("/predict", json=EXAMPLE, headers=KEY)
    assert (value(ok), value(reviews)) == (before[0] + 1, before[1] + 1)
    client.get("/no/such/path/1")
    assert "/no/such/path" not in client.get("/metrics").text


def test_drift_is_published_only_for_a_full_window(client, monkeypatch):
    small = DriftWindow(main.app.state.model.card["reference"], size=50)
    monkeypatch.setattr(main.app.state, "window", small)
    main.monitoring.DRIFT.clear()
    client.post("/predict/batch", json={"customers": [EXAMPLE] * 49}, headers=KEY)
    assert 'feature_drift_psi{feature="late_1"}' not in client.get("/metrics").text
    client.post("/predict", json=EXAMPLE, headers=KEY)
    line = next(x for x in client.get("/metrics").text.splitlines() if x.startswith('feature_drift_psi{feature="late_1"}'))
    # fifty identical late customers look nothing like the training data
    assert float(line.split()[-1]) > 0.2


def test_model_info(client):
    info = client.get("/model/info").json()
    assert {"model_version", "threshold", "metrics", "gate", "training_rows"} <= set(info) and "reference" not in info


def test_openapi_documents_every_endpoint(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert set(paths) == {"/predict", "/predict/batch", "/explain", "/model/info", "/health", "/ready"}
    assert all(op["description"] for methods in paths.values() for op in methods.values())
    assert client.get("/docs").status_code == 200
