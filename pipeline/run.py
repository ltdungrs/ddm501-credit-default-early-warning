"""
The whole pipeline: ingest, check data, train, evaluate, track, gate, register, promote.

    python -m pipeline.run                     the configuration chosen by the experiments
    python -m pipeline.run --shuffle-labels    a deliberately useless model, to see the gate stop it
"""

import argparse
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold

from credit.drift import SCORE, WATCHED, make_reference
from credit.features import FEATURES, build_features
from credit.model import CARD_FILE, MODEL_FILE, CreditModel, sha256
from credit.quality import LABEL, find_problems, find_warnings
from pipeline import gate, ingest, tracking
from pipeline.groups import GROUP_ORDER, make_groups, recall_gap
from pipeline.learners import fit_lgbm, fit_logistic
from pipeline.metrics import COST_MISS, THRESHOLDS, cost_curve, decision, quality

CONFIG_FILE = Path(__file__).with_name("config.json")


def out_of_fold(x, y, config: dict, folds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Predictions for every development row by models that never saw it: LightGBM and logistic regression."""
    boosted, logistic = np.zeros(len(y)), np.zeros(len(y))
    for train, held in StratifiedKFold(folds, shuffle=True, random_state=config["seed"]).split(x, y):
        boosted[held] = fit_lgbm(x[train], y[train], config, config["seed"]).predict(x[held])
        logistic[held] = fit_logistic(x[train], y[train], config["logistic_C"]).predict_proba(x[held])[:, 1]
    return boosted, logistic


def write_release(folder: Path, dev, config: dict, y_train=None) -> dict:
    """Train on the development set, write the model file and its card, and run the gate."""
    raw, y = ingest.raw_matrix(dev), dev[LABEL].to_numpy()
    y_train = y if y_train is None else y_train
    x = build_features(raw)
    boosted, logistic = out_of_fold(x, y_train, config)
    # Scored against the true labels, also when training used shuffled ones
    measured, baseline = quality(y, boosted), quality(y, logistic)
    # The experiments fix the threshold from five seeds; without that value, use the cheapest one of this run
    threshold = config.get("threshold") or float(THRESHOLDS[cost_curve(y, boosted).argmin()])
    flagged = boosted >= threshold
    groups = make_groups(dev)
    gaps = {name: recall_gap(y, flagged, groups[name], min_rows=min(1000, len(dev) // 20)) for name in GROUP_ORDER}

    fit_lgbm(x, y_train, config, config["seed"]).save_model(str(folder / MODEL_FILE))
    card = {
        "model_version": "unregistered", "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "model_sha256": sha256(folder / MODEL_FILE), "data_sha256": ingest.SHA256, "training_rows": len(dev),
        "features": FEATURES, "config": config, "threshold": threshold, "cost_ratio": COST_MISS,
        "metrics": {k: round(float(v), 4) for k, v in measured.items()},
        "decision": {k: round(float(v), 4) for k, v in decision(y, flagged).items()},
        "reference": {f: make_reference(x[:, FEATURES.index(f)]) for f in WATCHED} | {SCORE: make_reference(boosted)},
    }
    (folder / CARD_FILE).write_text(json.dumps(card, indent=1), "utf-8")
    card["gate"] = gate.check(measured, baseline, gaps, CreditModel(folder), raw)
    card["recall_gaps"] = {k: round(v, 4) for k, v in gaps.items()}
    (folder / CARD_FILE).write_text(json.dumps(card, indent=1), "utf-8")
    return card


def main() -> int:
    """Run the pipeline. Exit code 1 means the data or the model was refused."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_FILE)
    parser.add_argument("--shuffle-labels", action="store_true")
    parser.add_argument("--no-promote", action="store_true", help="register, but keep serving the current version")
    args = parser.parse_args()
    config = json.loads(args.config.read_text("utf-8"))

    data = ingest.load()
    print(f"[1/5] ingest: {len(data)} rows")
    problems = find_problems(data)
    if problems:
        print("[2/5] data refused:", *problems, sep="\n  - ")
        return 1
    print("[2/5] data accepted; worth knowing:", find_warnings(data))

    dev, _ = ingest.split(data)
    y_train = np.random.default_rng(0).permutation(dev[LABEL].to_numpy()) if args.shuffle_labels else None
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        card = write_release(folder, dev, config, y_train)
        print(f"[3/5] trained on {len(dev)} rows, threshold {card['threshold']}, metrics {card['metrics']}")
        verdict = card["gate"]
        for name, result in verdict["checks"].items():
            print(f"      {'ok  ' if result['passed'] else 'FAIL'} {name}: {result['value']}")
        for text in verdict["warnings"]:
            print("      warning:", text)
        print("[4/5] gate:", "passed" if verdict["passed"] else "FAILED")
        numbers = card["metrics"] | {f"oof_{k}": v for k, v in card["decision"].items()}
        numbers |= {f"recall_gap_{k}": v for k, v in card["recall_gaps"].items()}
        tags = {"stage": "candidate", "gate": "passed" if verdict["passed"] else "failed", "data_sha256": ingest.SHA256}
        name = "candidate-shuffled-labels" if args.shuffle_labels else "candidate"
        run_id = tracking.log_run(name, config, numbers, tags, folder)
    version = tracking.register(run_id, verdict["passed"])
    print(f"[5/5] registered as version {version}, run {run_id}")
    if not verdict["passed"]:
        return 1
    if not args.no_promote:
        print("      released to", tracking.promote(version))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
