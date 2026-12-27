"""Drift: false alarms by window size, then three simulated shifts. The shifts are made up. See PLAN.md."""

import json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from common import LOCAL, RESULTS, TEST, X, Y
from credit.drift import SCORE, WATCHED, assign, make_reference, psi
from credit.features import FEATURES, build_features
from credit.quality import LABEL
from pipeline import ingest
from pipeline.learners import fit_lgbm
from pipeline.metrics import cost_per_1000

S = json.loads((RESULTS / "selection.json").read_text())
MODEL = fit_lgbm(X, Y, S["config"], 42)
REFERENCE = {f: make_reference(X[:, FEATURES.index(f)]) for f in WATCHED} | {SCORE: make_reference(np.load(LOCAL / "oof.npz")["selected"][:, 0])}


def all_psi(x, p):
    """PSI of every watched value."""
    values = {f: x[:, FEATURES.index(f)] for f in WATCHED} | {SCORE: p}
    return {n: psi(r["share"], np.bincount(assign(values[n], r["edges"]), minlength=len(r["share"]))) for n, r in REFERENCE.items()}


if __name__ == "__main__":
    raw, y = ingest.raw_matrix(TEST), TEST[LABEL].to_numpy()
    x = build_features(raw)
    p = MODEL.predict(x)
    rng = np.random.default_rng(42)
    rows = []
    for size in (200, 500, 1000, 2000):
        draws = pd.DataFrame([all_psi(x[i], p[i]) for i in (rng.choice(len(x), size, replace=False) for _ in range(500))])
        rows.append({"window": size, "false_alarm_above_0.1": (draws.max(axis=1) > 0.1).mean(), "false_alarm_above_0.2": (draws.max(axis=1) > 0.2).mean(),
                     "median_of_largest_psi": draws.max(axis=1).median(), "highest_psi_seen": draws.max().max()})
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "drift_false_alarms.csv", index=False)
    print(pd.DataFrame(rows))

    bills, late, limit = raw.copy(), raw.copy(), raw.copy()
    bills[:, 7:13] *= 1.5
    hit = rng.random(len(raw)) < 0.3
    late[hit, 1] = np.clip(np.maximum(late[hit, 1], 0) + 1, 1, 9)
    limit[:, 0] *= 0.5
    rows = []
    for name, shifted in (("no shift", raw), ("bills x 1.5", bills), ("30% one month later", late), ("credit limit x 0.5", limit)):
        xs = build_features(shifted)
        ps = MODEL.predict(xs)
        rows.append({"scenario": name, **all_psi(xs, ps), "roc_auc": roc_auc_score(y, ps), "brier": np.mean((ps - y) ** 2), "mean_predicted": ps.mean(),
                     "observed_rate": y.mean(), "review_rate": (ps >= S["threshold"]).mean(), "cost_per_1000": cost_per_1000(y, ps >= S["threshold"])})
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "drift_scenarios.csv", index=False)
    print(pd.DataFrame(rows).round(3).T)
