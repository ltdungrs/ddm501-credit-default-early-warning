"""The candidate models, all behind the same fit/predict functions."""

import itertools

import lightgbm as lgb
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from credit.features import DELAY_FEATURES, FEATURES

LOGISTIC_C = [0.01, 0.1, 1, 10]
GRID = [
    {"num_leaves": leaves, "trees": trees, "min_data_in_leaf": rows}
    for leaves, trees, rows in itertools.product([7, 15, 31], [100, 200, 400], [50, 200])
]


def lgbm_params(config: dict, seed: int, threads: int = 1) -> dict:
    """LightGBM parameters for one setting."""
    params = {
        "objective": "binary", "learning_rate": 0.05, "num_leaves": config["num_leaves"],
        "min_data_in_leaf": config["min_data_in_leaf"], "bagging_fraction": 0.8, "bagging_freq": 1,
        "feature_fraction": 0.8, "seed": seed, "deterministic": True, "force_row_wise": True,
        "num_threads": threads, "verbosity": -1,
    }
    if config.get("monotone"):
        params["monotone_constraints"] = [int(f in DELAY_FEATURES) for f in FEATURES]
        params["monotone_constraints_method"] = "advanced"
    return params


def fit_lgbm(x, y, config: dict, seed: int, weight=None, threads: int = 1) -> lgb.Booster:
    """Train a LightGBM model."""
    names = FEATURES if x.shape[1] == len(FEATURES) else "auto"
    data = lgb.Dataset(x, y, weight=weight, feature_name=names)
    return lgb.train(lgbm_params(config, seed, threads), data, num_boost_round=config["trees"])


def fit_logistic(x, y, c: float):
    """Train a logistic regression; the scaler learns from the training rows only."""
    return make_pipeline(StandardScaler(), LogisticRegression(alpha=1 / c, max_iter=5000)).fit(x, y)


def reweigh(y, group) -> np.ndarray:
    """Weights that make group and label independent in the training data (Kamiran and Calders)."""
    y, group = np.asarray(y), np.asarray(group)
    weight = np.ones(len(y))
    for g in np.unique(group):
        for label in (0, 1):
            cell = (group == g) & (y == label)
            if cell.any():
                weight[cell] = (group == g).mean() * (y == label).mean() / cell.mean()
    return weight
