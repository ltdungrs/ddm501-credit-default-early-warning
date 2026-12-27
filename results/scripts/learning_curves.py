"""Learning curves by number of trees and by training size. See PLAN.md."""

import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from common import RESULTS, X, Y, folds, run_all
from pipeline.learners import fit_lgbm, fit_logistic, lgbm_params

SELECTION = json.loads((RESULTS / "selection.json").read_text())
CONFIGS = {
    "selected": SELECTION["config"],
    "largest": {"num_leaves": 31, "trees": 400, "min_data_in_leaf": 50, "monotone": SELECTION["config"]["monotone"]},
}
FOLDS = folds(42)
SHARES = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]


def trees_job(name, k):
    """Log loss after each of 800 trees."""
    train, held = FOLDS[k]
    log = {}
    data = lgb.Dataset(X[train], Y[train])
    # "auc"-type early stopping is not used: the whole curve is wanted
    lgb.train(lgbm_params(CONFIGS[name], 42) | {"metric": ["binary_logloss", "average_precision"]}, data, 800,
              valid_sets=[data, lgb.Dataset(X[held], Y[held], reference=data)], valid_names=["train", "validation"],
              callbacks=[lgb.record_evaluation(log)])
    return pd.DataFrame({
        "config": name, "fold": k, "trees": np.arange(1, 801),
        "train_log_loss": log["train"]["binary_logloss"], "validation_log_loss": log["validation"]["binary_logloss"],
        "train_pr_auc": log["train"]["average_precision"], "validation_pr_auc": log["validation"]["average_precision"],
    })


def size_job(model, share, k):
    """Validation PR-AUC when only a share of the training fold is used."""
    train, held = FOLDS[k]
    part = np.random.default_rng(42 + k).permutation(train)[: int(share * len(train))]
    if model == "logistic":
        p = fit_logistic(X[part], Y[part], SELECTION["logistic_C"]).predict_proba(X[held])[:, 1]
    else:
        p = fit_lgbm(X[part], Y[part], SELECTION["config"], 42).predict(X[held], num_threads=1)
    return {"model": model, "share": share, "rows": len(part), "fold": k, "pr_auc": average_precision_score(Y[held], p)}


if __name__ == "__main__":
    curve = pd.concat(run_all(trees_job, [(n, k) for n in CONFIGS for k in range(5)]))
    curve.groupby(["config", "trees"]).agg(["mean", "std"]).drop(columns="fold", level=0).pipe(
        lambda d: d.set_axis(["_".join(c) for c in d.columns], axis=1)).round(6).to_csv(RESULTS / "learning_curve_trees.csv")
    size = pd.DataFrame(run_all(size_job, [(m, s, k) for m in ("logistic", "selected") for s in SHARES for k in range(5)]))
    size.round(6).to_csv(RESULTS / "learning_curve_size.csv", index=False)
    mean = curve.groupby(["config", "trees"])[["train_log_loss", "validation_log_loss", "validation_pr_auc"]].mean()
    for name, config in CONFIGS.items():
        part = mean.loc[name]
        print(name, "used", config["trees"], part.loc[config["trees"]].round(4).to_dict(), "| lowest at",
              part.validation_log_loss.idxmin(), round(part.validation_log_loss.min(), 4), "| at 800", part.loc[800].round(4).to_dict())
    print(size.groupby(["model", "rows"]).pr_auc.agg(["mean", "std"]).round(4))
