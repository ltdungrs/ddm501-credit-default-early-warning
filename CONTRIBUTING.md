# Contributing

Course DDM501, lecturer Ngữ Huỳnh Công Việt.

## Team and contribution

| Member | Contribution |
|---|---|
| Lê Trung Dũng | 25% |
| Lâm Quốc Đạt | 25% |
| Hoàng Phi Hải | 25% |
| Bùi Tiến Thịnh | 25% |

The group declares that all four members contributed equally to every stage.

## Workflow

1. Branch from `dev`: `feature/<topic>` or `fix/<topic>`. `main` holds only what has been shown to work.
2. Make the change together with its test.
3. Run the checks:
   ```bash
   docker compose run --rm --no-deps pipeline ruff check .
   docker compose run --rm --no-deps pipeline python -m pytest
   ```
4. Open a pull request that says what changed, why, and how it was checked. Another member reviews it.

## Rules

- Never commit the dataset, model files, MLflow stores, logs or secrets. `.gitignore` already excludes them.
- Never add sex, age, education or marital status to `credit/features.py`. A test fails if somebody does.
- Features are computed in one place, `credit/features.py`, for training and for the API.
- A model reaches users only through the release gate. Do not loosen a limit in `pipeline/gate.py` to let a model pass; explain the
  change in the pull request and get it reviewed.
- An API change needs a success test, an invalid-input test and an updated `docs/API.md`.
- An alert change needs a case in `monitoring/alerts_test.yml`.
- Experiments follow `results/PLAN.md`: write the rules down first, and never use the test set to choose anything.
