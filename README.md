# Early warning for credit card default

[![ci](https://github.com/ltdungrs/ddm501-credit-default-early-warning/actions/workflows/ci.yml/badge.svg)](https://github.com/ltdungrs/ddm501-credit-default-early-warning/actions/workflows/ci.yml)

DDM501 final project. The service estimates how likely a card holder is to miss next month's payment, so that a credit officer knows
whom to review first. It suggests a review; it never refuses a customer.

It includes data checks, training, an MLflow registry with a release gate, a FastAPI service, Prometheus and Grafana monitoring with
alert rules, a fairness audit, tests, and a GitHub Actions workflow.

## Quick start

Needs Docker with Compose v2 and about 3 GB of disk space.

```bash
cp .env.example .env        # then change the two passwords inside
docker compose up -d --build
docker compose run --rm pipeline python -m pipeline.run     # download, check, train, gate, release
docker compose restart api
```

The very first start is slow because MLflow creates its database (about 2.5 minutes on the test laptop); the second command waits for it.
Until a model is released, the API runs but is reported as `unhealthy`. That is expected.

Ask for a prediction, using the key you wrote in `.env`:

```bash
curl -X POST http://localhost:28000/predict -H "X-API-Key: <your key>" -H "Content-Type: application/json" \
  -d '{"limit_bal":50000,"repay_status":[2,2,0,0,0,0],"bill_amt":[48000,47200,45100,43900,42000,40500],"pay_amt":[0,1500,1800,1700,1600,1500]}'
```

| Page | Address |
|---|---|
| API documentation (Swagger) | http://localhost:28000/docs |
| MLflow | http://localhost:25000 |
| Prometheus alerts | http://localhost:29090/alerts |
| Grafana (user `admin`) | http://localhost:23000 |

All ports listen on this computer only. Stop with `docker compose down`; add `-v` to delete the stored history as well.

## Results

Test set of 5,993 customers, scored once. The cost assumes that missing a defaulter costs 5 times a needless review.

| Method | PR-AUC | ROC-AUC | Recall | Cost per 1,000 |
|---|---|---|---|---|
| Review everybody | 0.221 | 0.500 | 1.000 | 779 |
| Rule: review who is late now | 0.425 | 0.692 | 0.503 | 662 |
| Logistic regression | 0.526 | 0.756 | 0.692 | 592 |
| **LightGBM (released)** | **0.557** | **0.778** | **0.747** | **571** |

The cost difference to logistic regression is not certain: 95% interval from -42 to +2. One prediction takes 1.8 ms at the 95th
percentile, and the service answers about 815 requests per second with 8 clients on a laptop.

Every number comes from a file in `results/`. The rules were fixed beforehand in [results/PLAN.md](results/PLAN.md).

## Structure

```
credit/        shared code: features, data rules, model file, drift
pipeline/      ingest, train, evaluate, gate, register, promote
app/           FastAPI service and its metrics
monitoring/    Prometheus rules and their tests, Grafana dashboard
tests/         unit, integration, data quality, model validation
results/       plan, scripts, tables, figures, screenshots
docs/          API, user guide, responsible AI, demo script
.github/       CI workflow
```

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md): diagrams, choices, trade-offs
- [docs/API.md](docs/API.md): endpoints, fields, errors
- [docs/USER_GUIDE.md](docs/USER_GUIDE.md): operating the service, reacting to alerts, going back a version
- [docs/RESPONSIBLE_AI.md](docs/RESPONSIBLE_AI.md): fairness, privacy, risks
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md): 15 to 20 minute demo, in Vietnamese
- [CONTRIBUTING.md](CONTRIBUTING.md): development and tests

## Rebuilding the results

Data, models and MLflow stores are not in Git. After the quick start, run the scripts in this order inside the pipeline container
(`docker compose run --rm pipeline python results/scripts/<name>.py`):

`cross_validation`, `learning_curves`, `final_test`, `audit`, `drift`, `load_test`, `plots`

`mutation_check` damages a temporary copy of the code and also runs in the container. `alert_demo.py` and `failure_checks.sh` start and
stop containers; run them on the host.
`final_test` refuses to run again while its result file exists.

## Known limits

- The model catches only 38% of the defaulters who were never late in six months.
- Data are from Taiwan in 2005. Retrain and audit on local data before any real use.
- The 5:1 cost is an assumption borrowed from another dataset.
- Honest customers with high-school education are reviewed more often than those with a graduate degree.
- One machine, no encryption in transit, no user accounts. Alerts are shown but not sent to anybody.

## Data

I. Yeh (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.
Licence: CC BY 4.0.
