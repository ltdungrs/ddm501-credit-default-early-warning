"""Prometheus measurements, including live drift. No customer value is ever stored or used as a label."""

import threading
import time
from collections import deque

import numpy as np
from fastapi import FastAPI, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from credit.drift import SCORE, WATCHED, assign, psi
from credit.features import FEATURES

REQUESTS = Counter("http_requests_total", "HTTP requests", ["method", "path", "status"])
LATENCY = Histogram("http_request_duration_seconds", "Time to answer", ["path"],
                    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5))
DECISIONS = Counter("predictions_total", "Customers scored", ["decision"])
PROBABILITY = Histogram("predicted_probability", "Predicted default probability",
                        buckets=[i / 10 for i in range(1, 11)])
MODEL_LOADED = Gauge("model_loaded", "1 if a model is ready")
MODEL_INFO = Gauge("model_info", "Always 1; the label holds the version", ["version"])
DRIFT = Gauge("feature_drift_psi", "PSI of the recent window against the development data", ["feature"])
DRIFT_ROWS = Gauge("drift_window_rows", "Customers in the drift window")
EXPECTED_REVIEW = Gauge("expected_review_rate", "Review rate measured on development data")

# Smallest window tried that gave no PSI above 0.2 without a real shift (results/drift_false_alarms.csv)
WINDOW = 200


class DriftWindow:
    """Bin numbers of the last WINDOW customers. Bin numbers, not values, so no record can be read back."""

    def __init__(self, reference: dict, size: int = WINDOW):
        self.reference = reference
        self.names = [*WATCHED, SCORE]
        self.columns = [FEATURES.index(f) for f in WATCHED]
        self.rows: deque = deque(maxlen=size)
        self.lock = threading.Lock()

    def add(self, features: np.ndarray, scores: np.ndarray) -> None:
        """Remember which bins these customers fall into."""
        values = [*features[:, self.columns].T, scores]
        bins = [assign(v, self.reference[n]["edges"]) for n, v in zip(self.names, values, strict=True)]
        with self.lock:
            self.rows.extend(np.column_stack(bins).tolist())

    def publish(self) -> None:
        """Refresh the gauges. PSI is only published for a full window, small ones raise false alarms."""
        with self.lock:
            rows = np.array(self.rows)
        DRIFT_ROWS.set(len(rows))
        if len(rows) < self.rows.maxlen:
            return
        for i, name in enumerate(self.names):
            share = self.reference[name]["share"]
            DRIFT.labels(name).set(psi(share, np.bincount(rows[:, i], minlength=len(share))))


class Measure:
    """Count and time every request. Plain ASGI: cheaper than the function-style middleware of Starlette."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        """Pass the request on and remember the status code on its way out."""
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        start, status = time.perf_counter(), 500

        async def watch(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, watch)
        finally:
            # The route template, not the raw URL: unknown paths must not create endless labels
            path = getattr(scope.get("route"), "path", "unmatched")
            REQUESTS.labels(scope["method"], path, str(status)).inc()
            LATENCY.labels(path).observe(time.perf_counter() - start)


def setup(app: FastAPI) -> None:
    """Measure every request and add GET /metrics."""

    app.add_middleware(Measure)

    @app.get("/metrics", include_in_schema=False)
    def metrics():
        if app.state.window is not None:
            app.state.window.publish()
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
