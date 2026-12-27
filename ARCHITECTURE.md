# Architecture

## 1. Problem and requirements

**Situation.** A bank has many card holders. Some will not pay next month. If officers learn of it early, they can call, offer a payment
plan or look at the limit. They cannot call everybody, so they need a ranking.

**Users and use cases**

| User | Use case | Served by |
|---|---|---|
| Credit officer | Monthly list of customers to review | `POST /predict/batch` |
| Credit officer | "Why is this customer on the list?" | `POST /explain` |
| Data scientist | Compare models, release one, go back | MLflow, `pipeline.run`, `pipeline.promote` |
| Operator | Is the service healthy, has the data moved? | Grafana, Prometheus alerts |
| Risk and compliance | Which model made this decision, is any group treated worse? | model version in every answer, `docs/RESPONSIBLE_AI.md` |

**Measures of success** (set in `results/PLAN.md` before training, except the business target, which is an assumption)

| Level | Measure | Target |
|---|---|---|
| Business | Cost per 1,000 customers, if a missed defaulter costs 5 and a needless review 1 (assumed) | Lower than reviewing everybody, nobody, or only those who are late now |
| Model | PR-AUC; ROC-AUC; Brier; calibration error | At least 0.01 above logistic regression; 0.75; at most 0.15; at most 0.03 |
| Model | Recall gap between sexes | At most 0.05 |
| System | p95 of `/predict` with one client; failed requests with 8 clients; ready after start | 50 ms; none; 30 s |

**In scope:** scoring existing card holders, one release at a time, one machine. **Out of scope:** approving new cards, automatic
decisions, automatic retraining, several machines, user accounts, alert messages by e-mail.

**Constraints:** public data from Taiwan in 2005 with one time period; a laptop without GPU; everything must start with Docker Compose;
protected attributes may not be model inputs.

## 2. Overview

```
 TRAINING (one-off container "pipeline")                                  SERVING (always on)

 UCI file ─► ingest ─► data checks ─► features ─► train + 5-fold check    officer / software
             SHA-256    refuse: stop    credit/        │                        │ HTTP + API key
                                                       ▼                        ▼
                                                 release gate            ┌─────────────┐
                                              fail │      │ pass        │  api :28000 │◄─ reads models/ once,
                                                   ▼      ▼             │  FastAPI    │   checks SHA-256
                                              ┌───────────────┐          └──────┬──────┘
                                              │ mlflow :25000 │                 │ /metrics, every 5 s
                                              │ runs, registry│                 ▼
                                              └───────┬───────┘        ┌──────────────────┐
                                        promote       │                │ prometheus :29090│ 6 alert rules
                                     (version N) ─────┘                └────────┬─────────┘
                                          │                                     ▼
                                          ▼                             ┌────────────────┐
                             models/vN/ + models/CURRENT ──► api        │ grafana :23000 │ dashboard from file
                                                                        └────────────────┘
```

The two halves share one Python package, `credit/`, and one folder, `models/`. The API does not talk to MLflow.

## 3. Components

| Component | Responsibility | Does not do |
|---|---|---|
| `credit/features.py` | The only place where features are computed | Read files |
| `credit/quality.py` | Rules the training data must meet | Repair data |
| `credit/model.py` | Load a release, check its hash, score, explain | Know about HTTP |
| `credit/drift.py` | PSI between recent and development data | Decide what to do about drift |
| `pipeline/ingest.py` | Download, verify, split | Look at the test set |
| `pipeline/run.py` | Ingest → checks → train → evaluate → track → gate → register → promote | Search for settings |
| `pipeline/gate.py` | Eight blocking checks | Be skipped: `promote` refuses versions that failed |
| `pipeline/tracking.py` | MLflow runs, registry, alias `champion`, copy of the approved files | |
| `app/` | HTTP, input checks, API key, measurements | Train |
| `monitoring/` | Scrape settings, alert rules and their tests, dashboard | |

## 4. Data flow

```
Training   raw file (30,000 x 25)
             ├─ drop 35 repeated rows ─► 29,965
             ├─ 80% development (23,972) ─► 5 folds ─► quality numbers for the gate
             │                          └─► final model ─► model.txt + release.json
             ├─ 20% test (5,993) ─► used once by results/scripts/final_test.py, never by the pipeline
             └─ sex, age, education, marital status ─► audit only, never features

Serving    JSON ─► schema check ─► 19 numbers ─► features (32) ─► LightGBM ─► probability ─► compare with threshold ─► JSON
             │ 401 / 422                                              │
             └ nothing stored                                         └► counters, histogram, bin numbers of last 200 ─► /metrics
```

`release.json` holds everything the API needs besides the trees: feature list, threshold, quality, gate result, data hash, model hash and
the reference shares for drift.

## 5. Technology choices

| Choice | Why | Alternative and why not |
|---|---|---|
| LightGBM | Best in cross-validation among the candidates; answers in under a millisecond; exact SHAP values built in | Logistic regression: simpler, PR-AUC 0.034 lower. Neural network: heavier, not tried |
| Model as text file | Loading cannot run code | Pickle: can run code when opened |
| FastAPI | Input checks and documentation come from the same type definitions | Flask: both by hand |
| MLflow | Runs and registry in one tool | Files and a spreadsheet: no version history |
| Prometheus + Grafana | Standard pair, rules and dashboards are files in git | A log file: no alerts |
| Docker Compose | One command on one machine | Kubernetes: more than one machine needs, we have one |
| SQLite for MLflow | No extra service | PostgreSQL: needed once several people train at the same time |

## 6. Trade-offs

| Decision | Gain | Price |
|---|---|---|
| API reads files, not the MLflow registry | Keeps working while MLflow is down; small image without MLflow | A release needs a copy step and a restart |
| Restart to change the model | Simple, no half-loaded state | A few seconds without answers; two copies behind a proxy would avoid it |
| One process per API container | Drift window and counters are in one place | Throughput is limited to one Python process; more copies need a shared store |
| Drift computed inside the API | No extra service, no customer data leaves memory | Window is lost at restart |
| Window of 200 customers | Reacts within seconds in a demo | Finds only large shifts; the 0.2 limit is a convention, not a proven threshold |
| Protected attributes left out | Service never sees them; PR-AUC cost +0.0004 | Per-group thresholds are impossible, and the audit needs a separate data source |
| Threshold from an assumed 5:1 cost | The decision rule is written down and can be changed | Sends about 46% of customers to review; with 2:1 the threshold would be 0.32 |

## 7. Growing beyond one machine

1. Put two API containers behind a proxy and restart them one at a time.
2. Move the drift window to a stream or a scheduled batch job, so that copies share it.
3. MLflow on PostgreSQL and object storage; `promote` writes to the same storage.
4. Add Alertmanager, TLS, user accounts and an audit log of requests.
