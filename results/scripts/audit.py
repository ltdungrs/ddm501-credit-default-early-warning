"""Error analysis, fairness, mitigation and SHAP, from saved predictions. Run after final_test.py. See PLAN.md."""

import json

import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, roc_auc_score

from common import DEV, LOCAL, RESULTS, TEST, X, Y, run_all, save_json
from credit.features import FEATURES, build_features
from credit.model import FAMILIES, family_of
from credit.quality import LABEL
from pipeline import ingest
from pipeline.groups import GROUP_ORDER, make_groups
from pipeline.learners import fit_lgbm
from pipeline.metrics import decision

S = json.loads((RESULTS / "selection.json").read_text())
F = json.loads((RESULTS / "final_test.json").read_text())
T = S["threshold"]
MEASURES = ["review_rate", "recall", "false_alarm", "precision", "roc_auc", "calibration"]


def measures(y, p, flag):
    """What is compared between groups."""
    d = decision(y, flag)
    return [d["review_rate"], d["recall"], d["false_alarm"], d["precision"],
            roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan, p.mean() - y.mean()]


def one_draw(y, p, flag, codes, n, seed):
    """Measures of every group in one bootstrap resample."""
    i = np.random.default_rng(seed).integers(0, len(y), len(y))
    return [measures(y[i][c], p[i][c], flag[i][c]) if (c := codes[i] == g).sum() > 5 else [np.nan] * 6 for g in range(n)]


def audit(y, p, flag, groups, attribute, draws=2000):
    """Group table and gaps with intervals. Groups below 1,000 development rows are shown but not used for gaps."""
    names = GROUP_ORDER[attribute]
    codes = groups[attribute].map({g: i for i, g in enumerate(names)}).to_numpy()
    large = [i for i, g in enumerate(names) if (G_DEV[attribute] == g).sum() >= 1000]
    sample = np.array(run_all(one_draw, [(y, p, flag, codes, len(names), s) for s in range(draws)]))
    rows = []
    point = np.array([measures(y[codes == g], p[codes == g], flag[codes == g]) for g in range(len(names))])
    low, high = np.nanpercentile(sample, [2.5, 97.5], axis=0)
    for g, name in enumerate(names):
        rows += [{"attribute": attribute, "group": name, "rows": int((codes == g).sum()), "default_rate": y[codes == g].mean(), "measure": m,
                  "value": point[g, j], "low": low[g, j], "high": high[g, j]} for j, m in enumerate(MEASURES)]
    gap = point[large].max(axis=0) - point[large].min(axis=0)
    spread = sample[:, large].max(axis=1) - sample[:, large].min(axis=1)
    g_low, g_high = np.nanpercentile(spread, [2.5, 97.5], axis=0)
    gaps = [{"attribute": attribute, "measure": m, "gap": gap[j], "low": g_low[j], "high": g_high[j]} for j, m in enumerate(MEASURES)]
    return rows, gaps


G_DEV, G_TEST = make_groups(DEV), make_groups(TEST)
Y_TEST = TEST[LABEL].to_numpy()

if __name__ == "__main__":
    oof, test = np.load(LOCAL / "oof.npz"), np.load(LOCAL / "test.npz")
    p_dev, p_test = oof["selected"][:, 0], test["selected"]

    # Error analysis
    rows = []
    late = X[:, FEATURES.index("late_1")]
    status = np.select([DEV.PAY_0 == -2, DEV.PAY_0 == -1, DEV.PAY_0 == 0, late == 1, late == 2], ["-2", "-1", "0", "1", "2"], "3+")
    never = np.where(X[:, FEATURES.index("late_max")] == 0, "never late in 6 months", "late at least once")
    limit = pd.qcut(DEV.LIMIT_BAL, 4, labels=["Q1", "Q2", "Q3", "Q4"]).astype(str)
    for dimension, group in (("latest_status", status), ("history", never), ("limit_quartile", limit)):
        for g in sorted(set(group)):
            i = np.asarray(group) == g
            rows.append({"dimension": dimension, "group": g, "rows": i.sum(), "defaulters": Y[i].sum(), "default_rate": Y[i].mean(),
                         "share_of_all_defaulters": Y[i].sum() / Y.sum(), "roc_auc": roc_auc_score(Y[i], p_dev[i]), "mean_predicted": p_dev[i].mean(), **decision(Y[i], p_dev[i] >= T)})
    pd.DataFrame(rows).round(4).to_csv(RESULTS / "error_groups.csv", index=False)

    # Fairness on both sets
    tables, gaps = [], []
    for part, y, p, groups in (("development", Y, p_dev, G_DEV), ("test", Y_TEST, p_test, G_TEST)):
        for attribute in GROUP_ORDER:
            a, b = audit(y, p, p >= T, groups, attribute)
            tables += [{"set": part, **r} for r in a]
            gaps += [{"set": part, **r} for r in b]
    pd.DataFrame(tables).round(4).to_csv(RESULTS / "fairness.csv", index=False)
    pd.DataFrame(gaps).round(4).to_csv(RESULTS / "fairness_gaps.csv", index=False)

    # Mitigation on the test set
    m = F["mitigation"]
    attribute, group = m["attribute"], G_TEST[m["attribute"]].to_numpy()
    own = p_test >= np.array([m["group_thresholds"][g] for g in group])
    out = []
    for name, p, flag in (("none", p_test, p_test >= T), ("M1 reweighing", test["reweighed"], test["reweighed"] >= m["threshold_reweighed"]),
                          ("M2 group thresholds", p_test, own)):
        group_rows, group_gaps = audit(Y_TEST, p, flag, G_TEST, attribute)
        gap = {g["measure"]: g for g in group_gaps}
        out.append({"method": name, "attribute": attribute, "recall_gap": gap["recall"]["gap"], "low": gap["recall"]["low"], "high": gap["recall"]["high"],
                    "false_alarm_gap": gap["false_alarm"]["gap"], "review_rate_gap": gap["review_rate"]["gap"], "pr_auc": average_precision_score(Y_TEST, p),
                    **decision(Y_TEST, flag), **{f"recall {g['group']}": g["value"] for g in group_rows if g["measure"] == "recall"}})
    pd.DataFrame(out).round(4).to_csv(RESULTS / "mitigation.csv", index=False)

    # SHAP of the deployed model (seed 42) on 2,000 test customers
    x = build_features(ingest.raw_matrix(TEST))
    pick = np.random.default_rng(42).choice(len(x), 2000, replace=False)
    model = fit_lgbm(X, Y, S["config"], 42)
    values = shap.TreeExplainer(model).shap_values(x[pick])
    np.savez_compressed(LOCAL / "shap.npz", values=values, x=x[pick])
    single = pd.DataFrame({"feature": FEATURES, "family": [family_of(f) for f in FEATURES], "mean_abs_shap": np.abs(values).mean(axis=0)})
    single.sort_values("mean_abs_shap", ascending=False).round(5).to_csv(RESULTS / "shap_features.csv", index=False)
    family = {f: np.abs(values[:, [i for i, n in enumerate(FEATURES) if family_of(n) == f]].sum(axis=1)).mean() for f in FAMILIES}
    # How strongly the score still follows the attributes it never saw
    save_json("shap_families.json", {"mean_abs_shap_by_family": dict(sorted(family.items(), key=lambda kv: -kv[1])),
                                     "largest_difference_to_lightgbm": np.abs(values - model.predict(x[pick], pred_contrib=True)[:, :-1]).max()})
