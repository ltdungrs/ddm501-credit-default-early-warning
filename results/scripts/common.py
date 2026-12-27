"""Data, folds and output helpers shared by the experiment scripts."""

import json
import sys
import time
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
RESULTS = ROOT / "results"
# Per-customer predictions stay in the ignored data folder
LOCAL = ROOT / "data"
SEEDS = [42, 43, 44, 45, 46]
WORKERS = 6

from credit.features import build_features  # noqa: E402
from credit.quality import LABEL  # noqa: E402
from pipeline import ingest  # noqa: E402

DEV, TEST = ingest.split(ingest.load())
Y = DEV[LABEL].to_numpy()
X = build_features(ingest.raw_matrix(DEV))


def folds(seed: int):
    """Stratified 5 folds of the development set."""
    return list(StratifiedKFold(5, shuffle=True, random_state=seed).split(X, Y))


def run_all(function, jobs):
    """Run function(*job) for every job in parallel, keeping the order."""
    start = time.perf_counter()
    out = Parallel(n_jobs=WORKERS)(delayed(function)(*job) for job in jobs)
    print(f"{function.__name__}: {len(jobs)} jobs in {time.perf_counter() - start:.1f} s", flush=True)
    return out


def save_json(name: str, value) -> None:
    """Write rounded JSON."""
    def clean(v):
        if isinstance(v, dict):
            return {str(k): clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple, np.ndarray)):
            return [clean(x) for x in v]
        if isinstance(v, np.bool_):
            return bool(v)
        if isinstance(v, (float, np.floating)):
            return round(float(v), 6)
        return int(v) if isinstance(v, np.integer) else v
    (RESULTS / name).write_text(json.dumps(clean(value), indent=2) + "\n", "utf-8")
    print("wrote", name, flush=True)
