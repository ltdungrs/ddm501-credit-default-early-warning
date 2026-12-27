#!/usr/bin/env bash
# Picture of a web page of the running services, taken by a headless browser in a throw-away container.
# usage: screenshot.sh grafana|mlflow|swagger|prometheus NAME      -> results/screenshots/NAME.png
set -euo pipefail
export MSYS_NO_PATHCONV=1
cd "$(dirname "$0")/../.."
network=ddm501-final_default
case "$1" in
  grafana)    url='http://grafana:3000/d/credit/credit-default-service?kiosk&from=now-15m&to=now'; size=1600,1130 ;;
  mlflow)     url='http://localhost:5000/#/experiments/1/runs'; size=1600,1000 ;;
  registry)   url='http://localhost:5000/#/models/credit-default'; size=1600,700 ;;
  swagger)    url='http://api:8000/docs'; size=1300,1000 ;;
  prometheus) url='http://prometheus:9090/alerts'; size=1500,1000 ;;
esac
# MLflow answers requests only from pages opened as localhost, so its pictures are taken from inside its own network
[[ "$url" == *localhost* ]] && network=container:ddm501-final-mlflow-1
folder="$(pwd -W 2>/dev/null || pwd)/results/screenshots"
docker run --rm --network "$network" --shm-size 512m --user 0 --entrypoint sh -v "$folder:/out" kasmweb/chrome:1.18.0 -c \
  "/opt/google/chrome/chrome --headless=new --no-sandbox --disable-gpu --user-data-dir=/tmp/profile --hide-scrollbars --window-size=$size --virtual-time-budget=20000 --screenshot=/tmp/s.png '$url' >/dev/null 2>&1; cat /tmp/s.png > /out/$2.png"
ls -l "results/screenshots/$2.png"
