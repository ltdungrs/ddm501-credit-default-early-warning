"""Score the test set once. Refuses to run again. See PLAN.md."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from common import DEV, LOCAL, RESULTS, SEEDS, TEST, X, Y, folds, run_all, save_json
from credit.features import FEATURES, build_features
from credit.quality import LABEL
from pipeline import ingest
from pipeline.groups import GROUP_ORDER, make_groups, recall_gap
from pipeline.learners import fit_lgbm, fit_logistic, reweigh
from pipeline.metrics import THRESHOLDS, cost_curve, decision, ece, quality

S = json.loads((RESULTS / "selection.json").read_text())
G_DEV, G_TEST = make_groups(DEV), make_groups(TEST)
X_TEST, Y_TEST = build_features(ingest.raw_matrix(TEST)), TEST[LABEL].to_numpy()


def reweighed_fold(attribute, seed, k):
    """Out-of-fold predictions of the reweighed model; the weights use training rows only."""
    train, held = folds(seed)[k]
    w = reweigh(Y[train], G_DEV[attribute].to_numpy()[train])
    return held, fit_lgbm(X[train], Y[train], S["config"], seed, weight=w).predict(X[held], num_threads=1)


def fit_all(attribute, seed):
    """Test predictions of the selected and the reweighed model."""
    w = reweigh(Y, G_DEV[attribute])
    return (fit_lgbm(X, Y, S["config"], seed).predict(X_TEST, num_threads=1),
            fit_lgbm(X, Y, S["config"], seed, weight=w).predict(X_TEST, num_threads=1))


def quality_fast(y, p):
    """The four measures needed inside the bootstrap."""
    return {"pr_auc": average_precision_score(y, p), "roc_auc": roc_auc_score(y, p), "brier": np.mean((p - y) ** 2), "ece": ece(y, p)}


def group_thresholds(y, p, group, target):
    """Per group, the highest threshold that still reaches the target recall on the given data."""
    return {g: float(np.quantile(p[(group == g) & (y == 1)], 1 - target, method="lower")) for g in np.unique(group)}


if __name__ == "__main__":
    if (RESULTS / "final_test.json").exists():
        raise SystemExit("final_test.json exists: the test set has already been used")
    oof = np.load(LOCAL / "oof.npz")
    p_dev, t = oof["selected"][:, 0], S["threshold"]
    logistic_dev = oof["logistic"]
    t_logistic = float(THRESHOLDS[np.mean([cost_curve(Y, logistic_dev[:, i]) for i in range(5)], axis=0).argmin()])

    # The attribute to mitigate is picked on development data
    gaps = {a: recall_gap(Y, p_dev >= t, G_DEV[a]) for a in GROUP_ORDER}
    attribute = max(gaps, key=gaps.get)

    p_reweighed_dev = np.zeros(len(Y))
    for held, p in run_all(reweighed_fold, [(attribute, 42, k) for k in range(5)]):
        p_reweighed_dev[held] = p
    t_reweighed = float(THRESHOLDS[cost_curve(Y, p_reweighed_dev).argmin()])
    limits = group_thresholds(Y, p_dev, G_DEV[attribute].to_numpy(), float((p_dev >= t)[Y == 1].mean()))

    fitted = run_all(fit_all, [(attribute, s) for s in SEEDS])
    selected, reweighed = ([f[i] for f in fitted] for i in (0, 1))
    prior = np.full(len(Y_TEST), Y.mean())
    late = X_TEST[:, FEATURES.index("late_1")]
    logistic = fit_logistic(X, Y, S["logistic_C"]).predict_proba(X_TEST)[:, 1]

    np.savez_compressed(LOCAL / "test.npz", selected=selected[0], logistic=logistic, late=late, reweighed=reweighed[0],
                        reweighed_dev=p_reweighed_dev)
    seeds = pd.DataFrame([{"seed": s, **quality(Y_TEST, p), **decision(Y_TEST, p >= t)} for s, p in zip(SEEDS, selected, strict=True)])
    seeds.round(6).to_csv(RESULTS / "final_test_seeds.csv", index=False)

    # Bootstrap over customers
    models = {"prior": (prior, prior >= t), "rule_late": (late / 9, late > 0), "logistic": (logistic, logistic >= t_logistic),
              "selected": (selected[0], selected[0] >= t)}
    keep = ("pr_auc", "roc_auc", "brier", "ece")
    draws = []
    rng = np.random.default_rng(42)
    for _ in range(2000):
        i = rng.integers(0, len(Y_TEST), len(Y_TEST))
        row = {}
        for name, (p, flag) in models.items():
            q = quality_fast(Y_TEST[i], p[i]) if name != "prior" else {}
            row |= {f"{name}|{k}": q[k] for k in keep if k in q}
            row |= {f"{name}|{k}": v for k, v in decision(Y_TEST[i], flag[i]).items()}
        draws.append(row)
    draws = pd.DataFrame(draws)
    interval = lambda v: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
    scores = {n: {**quality(Y_TEST, p), **decision(Y_TEST, f)} for n, (p, f) in models.items()}
    save_json("final_test.json", {
        "test_rows": len(Y_TEST), "test_default_rate": Y_TEST.mean(), "threshold": t, "threshold_logistic": t_logistic,
        "scores_seed_42": scores,
        "selected_mean_over_seeds": seeds.drop(columns="seed").mean().to_dict(), "selected_sd_over_seeds": seeds.drop(columns="seed").std().to_dict(),
        "interval_95": {c: interval(draws[c]) for c in draws},
        "difference_selected_minus": {
            other: {k: {"value": scores["selected"][k] - scores[other][k], "interval_95": interval(draws[f"selected|{k}"] - draws[f"{other}|{k}"])}
                    for k in ("pr_auc", "roc_auc", "brier", "recall", "review_rate", "cost_per_1000")} for other in ("logistic", "rule_late")},
        "cost_review_nobody": 5000 * Y_TEST.mean(), "cost_review_everyone": 1000 * (1 - Y_TEST.mean()),
        "mitigation": {"attribute": attribute, "development_recall_gaps": gaps, "threshold_reweighed": t_reweighed, "group_thresholds": limits},
    })
