#!/usr/bin/env bash
# Start-up time and behaviour when something is wrong, on real containers. Needs the services running and API_KEY set.
# Output: results/failure_checks.txt, results/startup.csv
set -uo pipefail
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/../.."
URL=http://127.0.0.1:28000
ROOT="$(pwd -W 2>/dev/null || pwd)"
GOOD='{"limit_bal":50000,"repay_status":[2,2,0,0,0,0],"bill_amt":[48000,47200,45100,43900,42000,40500],"pay_amt":[0,1500,1800,1700,1600,1500]}'
FEMALE="${GOOD%\}},\"sex\":2}"
say() { printf '\n## %s\n' "$*"; }
call() { curl -s -m 10 -w ' [HTTP %{http_code}]\n' -H 'Content-Type: application/json' "$@"; }
key=(-H "X-API-Key: $API_KEY")
now() { python -c 'import time; print(time.time())'; }
alive() { until curl -fs -m 2 "$1/health" >/dev/null; do sleep 0.3; done; }
# A second API container with its own model folder, so the running service is left alone
trial() {
  docker rm -f ddm501-final-trial >/dev/null 2>&1
  docker run -d --name ddm501-final-trial -p 127.0.0.1:28001:8000 -e API_KEY="$API_KEY" -e MODEL_DIR=/models -v "$ROOT/data/trial:/models:ro" ddm501-final-api >/dev/null
  alive http://127.0.0.1:28001
  call http://127.0.0.1:28001/ready
  call "${key[@]}" -d "$GOOD" http://127.0.0.1:28001/predict
  docker logs ddm501-final-trial 2>&1 | grep ERROR | sed 's/^[0-9: ,-]*//'
}
fresh() { rm -rf data/trial; mkdir -p data/trial; cp -r models/v2 data/trial/v2; printf v2 > data/trial/CURRENT; }

{
say "Normal request";               call "${key[@]}" -d "$GOOD" $URL/predict
say "Explanation";                  call "${key[@]}" -d "$GOOD" $URL/explain
say "No API key";                   call -d "$GOOD" $URL/predict
say "Wrong API key";                call -H "X-API-Key: nope" -d "$GOOD" $URL/predict
say "Protected attribute sent";     call "${key[@]}" -d "$FEMALE" $URL/predict
say "Five months instead of six";   call "${key[@]}" -d "${GOOD/2,2,0,0,0,0/2,2,0,0,0}" $URL/predict
say "Not JSON";                     call "${key[@]}" -d "hello" $URL/predict
say "Wrong method";                 call $URL/predict

say "Model folder empty";           rm -rf data/trial; mkdir -p data/trial; trial
say "One byte added to the model";  fresh; printf ' ' >> data/trial/v2/model.txt; trial
say "Card is not JSON";             fresh; echo broken > data/trial/v2/release.json; trial
say "Docker status of the container without a usable model, after 45 s"
sleep 45; docker inspect ddm501-final-trial --format '{{.State.Health.Status}}, restarts: {{.RestartCount}}, user: {{.Config.User}}'
docker rm -f ddm501-final-trial >/dev/null; rm -rf data/trial

say "MLflow stopped: the API keeps answering"
docker compose stop mlflow 2>/dev/null; call "${key[@]}" -d "$GOOD" $URL/predict
docker compose restart api 2>/dev/null; alive $URL; echo "after an API restart, still without MLflow:"; call "${key[@]}" -d "$GOOD" $URL/predict
docker compose start mlflow 2>/dev/null

say "Go back to version 1, then to version 2"
until curl -fs -m 2 http://127.0.0.1:25000/health >/dev/null; do sleep 1; done
for version in 1 2; do
  docker compose run --rm pipeline python -m pipeline.promote --version $version 2>/dev/null
  docker compose restart api 2>/dev/null; alive $URL; call "${key[@]}" -d "$GOOD" $URL/predict
done
} | tee results/failure_checks.txt

echo "attempt,first_answer_s,healthy_s" > results/startup.csv
for i in 1 2 3 4 5; do
  docker compose rm -sf api >/dev/null 2>&1
  start=$(now); docker compose up -d --no-deps api >/dev/null 2>&1
  until curl -fs -m 2 $URL/ready >/dev/null; do sleep 0.2; done; first=$(now)
  until [ "$(docker inspect ddm501-final-api-1 --format '{{.State.Health.Status}}')" = healthy ]; do sleep 0.2; done; healthy=$(now)
  python -c "print(f'$i,{$first-$start:.1f},{$healthy-$start:.1f}')" >> results/startup.csv
done
cat results/startup.csv
