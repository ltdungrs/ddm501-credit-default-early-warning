"""Break the code on purpose, one place at a time, in a temporary copy. The tests have to notice every time."""

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SOURCE = ["app", "credit", "pipeline", "tests"]
MUTATIONS = [
    ("control: nothing changed", "credit/features.py", "", ""),
    ("payment divided by the wrong month's bill", "credit/features.py", "bill[:, 1], paid[:, 0]", "bill[:, 0], paid[:, 0]"),
    ("late and not-late codes mixed", "credit/features.py", "np.maximum(status, 0)", "np.abs(status)"),
    ("repeated customers kept in the split", "pipeline/ingest.py", 'df = df.drop_duplicates(subset=[c for c in COLUMNS if c != "ID"])', "pass"),
    ("missing values accepted", "credit/quality.py", "not df[COLUMNS].isna().any().any()", "True"),
    ("cost of a missed defaulter ignored", "pipeline/metrics.py", "miss * np.mean", "0 * np.mean"),
    ("decision reversed", "app/main.py", '"review" if p >= model.threshold else "no_review"', '"no_review" if p >= model.threshold else "review"'),
    ("API key not checked", "app/main.py", "if key is None or not secrets", "if False and not secrets"),
    ("missing model answers 200", "app/main.py", "response.status_code = 503", "pass"),
    ("error details in the log", "app/main.py", "type(error).__name__)\n        raise", "error)\n        raise"),
    ("changed model file accepted", "credit/model.py", 'if sha256(folder / MODEL_FILE) != self.card["model_sha256"]', "if False"),
    ("protected attribute accepted", "app/schemas.py", 'extra="forbid", json_schema_extra', 'extra="ignore", json_schema_extra'),
    ("gate ignores the gap between sexes", "pipeline/gate.py", 'gaps["sex"] <= LIMITS["recall_gap_sex_max"]', "True"),
    ("delay constraint removed", "pipeline/learners.py", 'if config.get("monotone")', "if False"),
    ("drift published for small windows", "app/monitoring.py", "if len(rows) < self.rows.maxlen", "if len(rows) < 1"),
]

if __name__ == "__main__":
    lines = ["mutation,tests_failed,noticed"]
    for name, file, old, new in MUTATIONS:
        with tempfile.TemporaryDirectory() as temp:
            copy = Path(temp)
            for folder in SOURCE:
                shutil.copytree(ROOT / folder, copy / folder, ignore=shutil.ignore_patterns("__pycache__"))
            shutil.copy(ROOT / "pytest.ini", copy)
            path = copy / file
            text = path.read_text("utf-8")
            assert old in text, name
            path.write_text(text.replace(old, new) if old else text, "utf-8")
            out = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=copy, capture_output=True, text=True).stdout
            assert "passed" in out or "failed" in out or "error" in out, "pytest did not run; use the pipeline container"
            failed = sum(int(n) for n in re.findall(r"(\d+) (?:failed|error)", out))
            lines.append(f"{name},{failed},{'yes' if failed else 'no'}")
            print(lines[-1], flush=True)
    (ROOT / "results" / "mutation_check.csv").write_text("\n".join(lines) + "\n", "utf-8")
