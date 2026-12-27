"""The released model: a LightGBM text file plus a JSON card. No pickle, so loading cannot run code."""

import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np

from credit.features import FEATURES, build_features

MODEL_FILE = "model.txt"
CARD_FILE = "release.json"

# Related columns move together, so their contributions are added up before being shown to a person
FAMILIES = {
    "late payments": ["late_"],
    "card use when not late": ["status_"],
    "credit limit": ["limit"],
    "bill amounts": ["bill_"],
    "share of limit used": ["usage_"],
    "payments made": ["paid_"],
}


def family_of(feature: str) -> str:
    """Name of the family a feature belongs to."""
    for family, prefixes in FAMILIES.items():
        if any(feature.startswith(p) for p in prefixes):
            return family
    raise KeyError(feature)


def sha256(path: Path) -> str:
    """SHA-256 of a file."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CreditModel:
    """A checked, ready-to-use release."""

    def __init__(self, folder: str | Path):
        folder = Path(folder)
        self.card = json.loads((folder / CARD_FILE).read_text("utf-8"))
        # The card records the hash of the approved file: a changed or half-copied file is refused
        if sha256(folder / MODEL_FILE) != self.card["model_sha256"]:
            raise ValueError("model file does not match the hash in the release card")
        if self.card["features"] != FEATURES:
            raise ValueError("release was built with a different feature list")
        self.booster = lgb.Booster(model_file=str(folder / MODEL_FILE))
        self.version = str(self.card["model_version"])
        self.threshold = float(self.card["threshold"])

    def score(self, features: np.ndarray) -> np.ndarray:
        """Default probability for rows of features."""
        # One thread: a request scores few rows, and parallel requests should not fight for cores
        return self.booster.predict(features, num_threads=1)

    def predict(self, raw: np.ndarray) -> np.ndarray:
        """Default probability for raw records (columns as in RAW_COLUMNS)."""
        return self.score(build_features(raw))

    def explain(self, raw: np.ndarray) -> tuple[float, dict[str, float]]:
        """
        Explain one record with exact TreeSHAP values computed by LightGBM.

        Returns the base value and one contribution per family, all in log-odds. Base plus the sum of the
        contributions gives the log-odds of the predicted probability.
        """
        values = self.booster.predict(build_features(raw), pred_contrib=True, num_threads=1)[0]
        families = dict.fromkeys(FAMILIES, 0.0)
        for name, value in zip(FEATURES, values[:-1], strict=True):
            families[family_of(name)] += float(value)
        return float(values[-1]), families
