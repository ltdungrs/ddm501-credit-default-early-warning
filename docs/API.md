# API

Interactive documentation: http://localhost:28000/docs (press **Authorize** and enter the API key).
Machine-readable: http://localhost:28000/openapi.json (copy: [openapi.json](openapi.json))

| Method | Path | Key | Purpose |
|---|---|---|---|
| POST | `/predict` | yes | Score one card holder |
| POST | `/predict/batch` | yes | Score 1 to 1,000 card holders |
| POST | `/explain` | yes | Score one card holder and show what moved the score |
| GET | `/model/info` | no | Version, training details, quality, release gate |
| GET | `/health` | no | The process answers |
| GET | `/ready` | no | 200 when predictions are possible, 503 without a model |
| GET | `/metrics` | no | Measurements for Prometheus |

## Input

All lists have six months, **latest month first**. Amounts are NT dollars.

| Field | Type | Allowed | Meaning |
|---|---|---|---|
| `limit_bal` | number | above 0 | Credit limit |
| `repay_status` | 6 integers | -2 to 9 | 1 to 9 = months late; -1 = paid duly; 0 and -2 = not late, not documented by the data source |
| `bill_amt` | 6 numbers | -10 to 10 million | Bill of each month; negative means credit |
| `pay_amt` | 6 numbers | 0 to 10 million | Amount paid in each month |

Any other field is refused. In particular, do not send sex, age, education or marital status.

```bash
curl -X POST http://localhost:28000/predict -H "Content-Type: application/json" -H "X-API-Key: $API_KEY" -d '{
  "limit_bal": 50000, "repay_status": [2, 2, 0, 0, 0, 0],
  "bill_amt": [48000, 47200, 45100, 43900, 42000, 40500], "pay_amt": [0, 1500, 1800, 1700, 1600, 1500]}'
```

```powershell
$customer = '{"limit_bal":50000,"repay_status":[2,2,0,0,0,0],"bill_amt":[48000,47200,45100,43900,42000,40500],"pay_amt":[0,1500,1800,1700,1600,1500]}'
Invoke-RestMethod -Method Post -Uri http://localhost:28000/predict -ContentType application/json -Headers @{"X-API-Key"=$env:API_KEY} -Body $customer
```

## Output

```json
{"probability": 0.6628, "decision": "review", "threshold": 0.16, "model_version": "2"}
```

`decision` is `review` when `probability` is at least `threshold`. Review means that a credit officer looks at the customer. It is not a
refusal, and nothing happens automatically.

`/explain` adds `base_value` and `reasons`:

```json
{
 "probability": 0.6628,
 "decision": "review",
 "threshold": 0.16,
 "model_version": "2",
 "base_value": -1.5424,
 "reasons": [
  {
   "name": "late payments",
   "contribution": 1.9029
  },
  {
   "name": "payments made",
   "contribution": 0.2428
  },
  {
   "name": "share of limit used",
   "contribution": 0.1103
  },
  {
   "name": "bill amounts",
   "contribution": -0.0894
  },
  {
   "name": "credit limit",
   "contribution": 0.0473
  },
  {
   "name": "card use when not late",
   "contribution": 0.0045
  }
 ]
}
```

Each contribution is in log-odds: positive raises the risk, negative lowers it, and `base_value` plus all contributions gives the
log-odds of `probability`. Contributions describe the model, not the cause of default.

## Errors

| Status | Meaning | What to do |
|---|---|---|
| 401 | Missing or wrong `X-API-Key` | Send the configured key |
| 422 | Invalid input; `detail` names the field and the reason, never the value | Correct the request |
| 500 | Unexpected error; no details are given to the caller | `docker compose logs api` |
| 503 | No usable model | Release a model, see the user guide |

One invalid customer refuses the whole batch.
