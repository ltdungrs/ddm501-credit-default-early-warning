"""Repeated cross-validation of every candidate, selection, variants, calibration and threshold. See PLAN.md."""

import numpy as np
import pandas as pd
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

from common import DEV, LOCAL, RESULTS, SEEDS, X, Y, folds, run_all, save_json
from credit.features import BASIC, FEATURES, PROTECTED
from pipeline.learners import GRID, LOGISTIC_C, fit_lgbm, fit_logistic
from pipeline.metrics import COST_MISS, THRESHOLDS, cost_curve, decision, ece, quality
from pipeline.tracking import log_run

FOLDS = {seed: folds(seed) for seed in SEEDS}
X_PROTECTED = np.hstack([X, DEV[PROTECTED].to_numpy(dtype=float)])
RAW_COLUMNS_ONLY = [FEATURES.index(f) for f in BASIC]


def name_of(config):
    return "lgbm_l{num_leaves}_t{trees}_m{min_data_in_leaf}".format(**config)


def fold_job(name, seed, k):
    """Predictions of one model on one held-out fold."""
    train, held = FOLDS[seed][k]
    x = X
    if name == "prior":
        return np.full(len(held), Y[train].mean())
    if name == "rule_late":
        return X[held, FEATURES.index("late_1")] / 9
    if name.startswith("logistic"):
        return fit_logistic(x[train], Y[train], MODELS[name]).predict_proba(x[held])[:, 1]
    config = MODELS[name]
    if name == "variant_raw_only":
        x = X[:, RAW_COLUMNS_ONLY]
    elif name == "variant_with_protected":
        x = X_PROTECTED
    return fit_lgbm(x[train], Y[train], config, seed).predict(x[held], num_threads=1)


def evaluate(names):
    """Fold scores and out-of-fold predictions (one column per seed) for each model."""
    jobs = [(n, s, k) for n in names for s in SEEDS for k in range(5)]
    parts = run_all(fold_job, jobs)
    rows = []
    for (n, s, k), p in zip(jobs, parts, strict=True):
        held = FOLDS[s][k][1]
        OOF.setdefault(n, np.zeros((len(Y), len(SEEDS))))[held, SEEDS.index(s)] = p
        rows.append({"model": n, "seed": s, "fold": k, **quality(Y[held], p)})
    return pd.DataFrame(rows)


OOF = {}
MODELS = {"prior": None, "rule_late": None}
MODELS |= {f"logistic_C{c}": c for c in LOGISTIC_C}
MODELS |= {name_of(c): c for c in GRID}

if __name__ == "__main__":
    scores = evaluate(list(MODELS))
    mean = scores.groupby("model").pr_auc.mean()

    # Selection rule of the plan
    trees = [n for n in MODELS if n.startswith("lgbm")]
    near_best = [n for n in trees if mean[n] >= mean[trees].max() - 0.001]
    chosen = min(near_best, key=lambda n: (MODELS[n]["num_leaves"] * MODELS[n]["trees"], -MODELS[n]["min_data_in_leaf"]))
    logistic = mean[[n for n in MODELS if n.startswith("logistic")]].idxmax()
    config = dict(MODELS[chosen])

    MODELS |= {"variant_raw_only": config, "variant_with_protected": config, "variant_monotone": {**config, "monotone": True}}
    scores = pd.concat([scores, evaluate([n for n in MODELS if n.startswith("variant")])])
    mean = scores.groupby("model").pr_auc.mean()
    monotone = bool(mean[chosen] - mean["variant_monotone"] <= 0.002)
    config["monotone"] = monotone
    final = "variant_monotone" if monotone else chosen

    # Calibration, cross-fitted: the calibrator never sees the fold it is applied to
    rows = []
    for i, s in enumerate(SEEDS):
        p = OOF[final][:, i]
        versions = {"raw": p, "sigmoid": np.zeros_like(p), "isotonic": np.zeros_like(p)}
        for train, held in FOLDS[s]:
            logit = np.log(p / (1 - p)).reshape(-1, 1)
            versions["sigmoid"][held] = LogisticRegression(alpha=1e-6).fit(logit[train], Y[train]).predict_proba(logit[held])[:, 1]
            versions["isotonic"][held] = IsotonicRegression(out_of_bounds="clip").fit(p[train], Y[train]).predict(p[held])
        rows += [{"seed": s, "method": m, "brier": brier_score_loss(Y, v), "ece": ece(Y, v)} for m, v in versions.items()]
    calibration = pd.DataFrame(rows)
    calibration.round(6).to_csv(RESULTS / "calibration.csv", index=False)
    brier = calibration.groupby("method").brier.mean()
    calibrator = "raw" if brier["raw"] - brier.min() < 0.0005 else brier.idxmin()

    # Threshold from the mean cost curve over seeds
    curves, choices = {}, []
    for model in (final, logistic, "rule_late"):
        for ratio in (2, 3, COST_MISS, 10, 20):
            curve = np.mean([cost_curve(Y, OOF[model][:, i], ratio) for i in range(len(SEEDS))], axis=0)
            curves[f"{model}|{ratio}"] = curve
            t = THRESHOLDS[curve.argmin()]
            choices.append({"model": model, "cost_ratio": ratio, "threshold": t, "cost": curve.min(), "theory": 1 / (1 + ratio),
                            "cost_at_050": curve[49], "review_nobody": 1000 * ratio * Y.mean(), "review_everyone": 1000 * (1 - Y.mean())})
    choices = pd.DataFrame(choices)
    choices.round(4).to_csv(RESULTS / "thresholds.csv", index=False)
    pd.DataFrame(curves, index=pd.Index(THRESHOLDS, name="threshold")).round(3).to_csv(RESULTS / "cost_curves.csv")
    threshold = float(choices[(choices.model == final) & (choices.cost_ratio == COST_MISS)].threshold.iloc[0])

    scores.round(6).to_csv(RESULTS / "cv_folds.csv", index=False)
    summary = scores.drop(columns=["seed", "fold"]).groupby("model").agg(["mean", "std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    summary.sort_values("pr_auc_mean", ascending=False).round(6).to_csv(RESULTS / "cv_summary.csv")
    # One MLflow run per model: settings and the mean over 25 folds
    for name, row in summary.iterrows():
        settings = MODELS[name] if isinstance(MODELS[name], dict) else {"C": MODELS[name]} if MODELS[name] else {}
        log_run(name, settings, {m: row[f"{m}_mean"] for m in ("pr_auc", "roc_auc", "brier", "log_loss", "ece", "f1_best", "cost_best")}
                | {"pr_auc_sd": row["pr_auc_std"]}, {"stage": "cross-validation", "folds": "25", "selected": str(name == final)})
    wide = scores.pivot_table(index=["seed", "fold"], columns="model", values="pr_auc")
    against = {n: {"mean": (wide[final] - wide[n]).mean(), "folds_better": int((wide[final] > wide[n]).sum())}
               for n in (logistic, "rule_late", chosen, "variant_raw_only", "variant_with_protected")}
    np.savez_compressed(LOCAL / "oof.npz", selected=OOF[final], logistic=OOF[logistic], rule_late=OOF["rule_late"])
    save_json("selection.json", {
        "best_in_grid": mean[trees].idxmax(), "selected": chosen, "final": final, "config": config, "logistic": logistic,
        "logistic_C": MODELS[logistic], "use_lgbm": mean[chosen] - mean[logistic] >= 0.01, "calibration": calibrator,
        "threshold": threshold, "pr_auc_difference_to": against,
        "decision_at_threshold": decision(Y, OOF[final][:, 0] >= threshold),
        "decision_logistic": decision(Y, OOF[logistic][:, 0] >= float(choices[(choices.model == logistic) & (choices.cost_ratio == COST_MISS)].threshold.iloc[0])),
        "decision_rule_late": decision(Y, OOF["rule_late"][:, 0] > 0),
        "development_rows": len(Y), "development_default_rate": Y.mean(),
    })
    print(summary["pr_auc_mean"].sort_values(ascending=False).round(4).to_string())
