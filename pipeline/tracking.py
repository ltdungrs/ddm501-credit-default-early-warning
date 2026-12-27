"""Everything that talks to MLflow: runs, registry, approved releases."""

import json
import os
import shutil
from pathlib import Path

import mlflow
from mlflow import MlflowClient

from credit.model import CARD_FILE, MODEL_FILE

EXPERIMENT = "credit-default"
MODEL_NAME = "credit-default"
CHAMPION = "champion"
MODELS = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
POINTER = "CURRENT"


def log_run(name: str, params: dict, metrics: dict, tags: dict | None = None, folder: Path | None = None) -> str:
    """Log one run and return its ID."""
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=name) as run:
        mlflow.log_params(params)
        mlflow.log_metrics({k: float(v) for k, v in metrics.items()})
        mlflow.set_tags(tags or {})
        if folder:
            mlflow.log_artifacts(str(folder), "release")
    return run.info.run_id


def register(run_id: str, passed: bool) -> str:
    """Add the release files of a run to the registry as a new version."""
    client = MlflowClient()
    if not client.search_registered_models(f"name = '{MODEL_NAME}'"):
        client.create_registered_model(MODEL_NAME, description="Probability that a card holder defaults next month")
    source = client.get_run(run_id).info.artifact_uri + "/release"
    version = client.create_model_version(MODEL_NAME, source, run_id, tags={"gate": "passed" if passed else "failed"})
    return version.version


def promote(version: str) -> Path:
    """
    Make a registered version the one the API serves.

    Copies its files to models/v<version>/ and only then moves the pointer file, so the API never sees half a
    release. Going back to an older version is the same call.
    """
    client = MlflowClient()
    entry = client.get_model_version(MODEL_NAME, version)
    if entry.tags.get("gate") != "passed":
        raise SystemExit(f"version {version} did not pass the release gate; not promoted")
    source = Path(client.download_artifacts(entry.run_id, "release"))
    target = MODELS / f"v{version}"
    shutil.rmtree(target, ignore_errors=True)
    target.mkdir(parents=True)
    shutil.copyfile(source / MODEL_FILE, target / MODEL_FILE)
    card = json.loads((source / CARD_FILE).read_text("utf-8")) | {"model_version": str(version), "run_id": entry.run_id}
    (target / CARD_FILE).write_text(json.dumps(card, indent=1), "utf-8")

    pointer = MODELS / (POINTER + ".new")
    pointer.write_text(target.name, "utf-8")
    pointer.replace(MODELS / POINTER)
    client.set_registered_model_alias(MODEL_NAME, CHAMPION, version)
    return target
