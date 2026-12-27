"""REST service for the credit default model."""

import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import Depends, FastAPI, HTTPException, Response, Security
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader

from app import monitoring
from app.schemas import Batch, BatchPrediction, Customer, Explanation, Health, Prediction, Reason
from credit.features import build_features
from credit.model import CreditModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("credit-api")


def load_model() -> CreditModel | None:
    """Load the release named in the CURRENT file. The service stays up without one and says so."""
    root = Path(os.getenv("MODEL_DIR", "models"))
    try:
        model = CreditModel(root / (root / "CURRENT").read_text("utf-8").strip())
    except Exception as error:
        logger.error("No usable model in %s: %s: %s", root, type(error).__name__, error)
        return None
    logger.info("Model version %s loaded", model.version)
    return model


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the model once, before the first request."""
    app.state.api_key = os.environ["API_KEY"]
    model = app.state.model = load_model()
    app.state.window = monitoring.DriftWindow(model.card["reference"]) if model else None
    monitoring.MODEL_LOADED.set(int(model is not None))
    if model:
        monitoring.MODEL_INFO.labels(model.version).set(1)
        monitoring.EXPECTED_REVIEW.set(model.card["decision"]["review_rate"])
    yield


app = FastAPI(
    title="Credit Default Early Warning API",
    version="1.0.0",
    description="Estimates the probability that a card holder defaults next month, so that a credit officer can review the "
                "riskiest customers first. The answer is advice; a person decides. Press **Authorize** to enter the API key.",
    lifespan=lifespan,
)
app.state.model = app.state.window = None
monitoring.setup(app)


@app.exception_handler(RequestValidationError)
def invalid_input(_, error: RequestValidationError) -> JSONResponse:
    """
    422 with the place and the reason, without echoing the values sent.

    The default handler echoes them, which repeats customer data and crashes with 500 when a value is NaN.
    """
    return JSONResponse({"detail": [{k: e[k] for k in ("loc", "msg", "type")} for e in error.errors()]}, 422)


async def require_key(key: Annotated[str | None, Security(APIKeyHeader(name="X-API-Key", auto_error=False))]) -> None:
    """401 without the right key. compare_digest takes the same time for every wrong key."""
    if key is None or not secrets.compare_digest(key.encode(), app.state.api_key.encode()):
        raise HTTPException(401, "Missing or wrong X-API-Key")


async def require_model() -> CreditModel:
    """503 while there is no model."""
    if app.state.model is None:
        raise HTTPException(503, "Model not loaded")
    return app.state.model


Model = Annotated[CreditModel, Depends(require_model)]
PROTECTED = {
    "dependencies": [Depends(require_key)],
    "tags": ["Prediction"],
    "responses": {401: {"description": "Missing or wrong API key"}, 500: {"description": "Unexpected error"},
                  503: {"description": "Model not loaded"}},
}


def score(model: CreditModel, rows: np.ndarray) -> list[Prediction]:
    """Score rows and update the measurements."""
    features = build_features(rows)
    probabilities = model.score(features)
    app.state.window.add(features, probabilities)
    answers = []
    for p in probabilities:
        decision = "review" if p >= model.threshold else "no_review"
        monitoring.DECISIONS.labels(decision).inc()
        monitoring.PROBABILITY.observe(p)
        answers.append(Prediction(probability=round(float(p), 4), decision=decision, threshold=model.threshold,
                                  model_version=model.version))
    return answers


def guarded(work):
    """Run work; details of an unexpected error go to the log, never to the caller."""
    try:
        return work()
    except Exception as error:
        # Type only: the message of a numerical error could contain customer values
        logger.error("Prediction failed: %s", type(error).__name__)
        raise HTTPException(500, "Prediction failed") from None


@app.post("/predict", response_model=Prediction, **PROTECTED)
async def predict(customer: Customer, model: Model):
    """Score one card holder."""
    # On the event loop, not in a worker thread: one score takes a fraction of a millisecond, less than the hand-over.
    # Batches stay in a thread, otherwise a large one would block /ready and /metrics.
    return guarded(lambda: score(model, np.array([customer.to_row()], dtype=float))[0])


@app.post("/predict/batch", response_model=BatchPrediction, **PROTECTED)
def predict_batch(batch: Batch, model: Model):
    """Score up to 1,000 card holders. One invalid record refuses the whole batch with 422."""
    return guarded(lambda: BatchPrediction(predictions=score(model, batch.to_rows())))


@app.post("/explain", response_model=Explanation, **PROTECTED)
def explain(customer: Customer, model: Model):
    """
    Score one card holder and show what moved the score.

    Contributions are SHAP values: they describe the model, not the causes of default. An explanation is not counted in
    the drift window.
    """
    def work():
        row = np.array([customer.to_row()], dtype=float)
        p = float(model.predict(row)[0])
        base, families = model.explain(row)
        ordered = sorted(families.items(), key=lambda item: -abs(item[1]))
        return Explanation(
            probability=round(p, 4), decision="review" if p >= model.threshold else "no_review", threshold=model.threshold,
            model_version=model.version, base_value=round(base, 4),
            reasons=[Reason(name=n, contribution=round(v, 4)) for n, v in ordered])
    return guarded(work)


@app.get("/model/info", tags=["Service"])
def model_info(model: Model) -> dict:
    """Version, training details, quality on development data, and the result of the release gate."""
    hidden = {"reference", "features"}
    return {k: v for k, v in model.card.items() if k not in hidden}


@app.get("/health", tags=["Service"])
def health() -> dict:
    """The process answers. Says nothing about the model."""
    return {"status": "alive"}


@app.get("/ready", response_model=Health, responses={503: {"model": Health}}, tags=["Service"])
def ready(response: Response):
    """200 when predictions are possible, 503 when no model is loaded. Docker watches this one."""
    model = app.state.model
    if model is None:
        response.status_code = 503
    return Health(status="ready" if model else "no_model", model_version=model.version if model else None)
