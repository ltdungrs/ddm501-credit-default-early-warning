# User and operations guide

## For a credit officer

- The service gives each card holder a probability of default next month and advises whether to review the account.
- Use `/explain` to see which groups of data raised or lowered the score. "late payments +1.2" means that late payments raised the risk.
- The advice can be wrong in both directions. On the test set, 36% of the customers sent to review defaulted, and 75% of the defaulters
  were sent to review.
- The model is weakest for people who have not been late in the last six months: it found 38% of the defaulters among them (development data).
- Do not use the score as the only reason to cut a limit or to close an account.

## Start and stop

```bash
cp .env.example .env            # then change both secrets
docker compose up -d --build
docker compose run --rm pipeline python -m pipeline.run     # download, check, train, release
docker compose restart api
docker compose ps               # api and mlflow show (healthy)
docker compose down             # add -v to delete MLflow, Prometheus and Grafana data as well
```

| Service | Address |
|---|---|
| API documentation | http://localhost:28000/docs |
| MLflow | http://localhost:25000 |
| Prometheus | http://localhost:29090/alerts |
| Grafana | http://localhost:23000 , user `admin`, password from `.env` |

If a port is taken, change it in `.env`.

## Release a new model

1. `docker compose run --rm pipeline python -m pipeline.run` trains, checks and registers a version. Exit code 1 means that the data or
   the model was refused; the served model does not change.
2. Look at the run in MLflow and compare it with the current one.
3. `docker compose restart api`, then `GET /model/info` shows the new version.

`--no-promote` registers without serving. **Go back** to an older version:

```bash
docker compose run --rm pipeline python -m pipeline.promote --version 1
docker compose restart api
```

## When an alert fires

| Alert | First steps |
|---|---|
| ApiDown | `docker compose ps`, `docker compose logs --tail 50 api`, `docker compose up -d api` |
| ModelNotLoaded | The log says why. Missing or changed file: promote a version again and restart |
| HighErrorRate | Read the log. If it started with a release, go back to the previous version |
| HighLatencyP95 | Look at requests per second and CPU. Send batches instead of single requests |
| DataDrift | Find the feature on the dashboard. Check the source first (units, currency, missing month). Retrain only when labels show worse quality |
| ReviewRateShift | Same as DataDrift; also tell the officers, because their workload changes |

Alerts are visible in Prometheus and Grafana. **Nobody is notified by e-mail or chat**: that needs Alertmanager, which is not included.

## Generate traffic for a demo

```bash
docker compose run --rm pipeline python -m pipeline.simulate_traffic --seconds 120
docker compose run --rm pipeline python -m pipeline.simulate_traffic --seconds 120 --shift bills
```

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `set API_KEY` when starting | `.env` is missing; copy `.env.example` |
| api stays `unhealthy` right after the first start | No model yet: run the pipeline, then `docker compose restart api` |
| MLflow needs a minute or more at the first start | It creates its database; later starts are faster |
| MLflow answers 403 | It is opened under a host name that is not in `--allowed-hosts` in `docker-compose.yml` |
| Dataset download fails | Check the network. Do not switch certificate checking off; the file's SHA-256 is verified as well |
