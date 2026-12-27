"""Latency and throughput from a second container on the same network. See PLAN.md.

    docker compose run --rm pipeline python results/scripts/load_test.py
"""

import http.client
import json
import os
import statistics
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from pipeline import ingest  # noqa: E402

HOST = os.environ["API_URL"].removeprefix("http://")
HEADERS = {"Content-Type": "application/json", "X-API-Key": os.environ["API_KEY"]}


def to_json(row) -> dict:
    """One customer in the format of the API."""
    v = [float(x) for x in row]
    return {"limit_bal": v[0], "repay_status": [int(x) for x in v[1:7]], "bill_amt": v[7:13], "pay_amt": v[13:19]}


def customers(n: int, seed: int = 42) -> list[dict]:
    """Random customers of the test set (inputs only)."""
    raw = ingest.raw_matrix(ingest.split(ingest.load())[1])
    return [to_json(r) for r in raw[np.random.default_rng(seed).integers(0, len(raw), n)]]


def worker(path, bodies, times, failures):
    """Send every body over one kept-alive connection."""
    connection = http.client.HTTPConnection(HOST, timeout=30)
    for body in bodies:
        start = time.perf_counter()
        connection.request("POST", path, body, HEADERS)
        answer = connection.getresponse()
        answer.read()
        times.append(1000 * (time.perf_counter() - start))
        if answer.status != 200:
            failures.append(answer.status)
    connection.close()


def run_round(path, bodies, clients):
    """One round: percentiles in ms, requests per second, failures."""
    times, failures = [], []
    threads = [threading.Thread(target=worker, args=(path, bodies[i::clients], times, failures)) for i in range(clients)]
    start = time.perf_counter()
    [t.start() for t in threads]
    [t.join() for t in threads]
    seconds = time.perf_counter() - start
    return [*np.percentile(times, [50, 95, 99]), len(bodies) / seconds, len(failures)]


if __name__ == "__main__":
    pool = customers(2000)
    single = [json.dumps(c) for c in pool]
    batch = lambda n: [json.dumps({"customers": [pool[(i * n + j) % len(pool)] for j in range(n)]}) for i in range(200)]
    cases = [("/predict", 1, 1, single), ("/predict", 1, 8, single), ("/predict", 1, 32, single), ("/explain", 1, 1, single),
             ("/predict/batch", 10, 1, batch(10)), ("/predict/batch", 100, 1, batch(100)), ("/predict/batch", 1000, 1, batch(1000))]
    lines = ["path,rows,clients,requests_per_round,p50_ms,p95_ms,p99_ms,requests_per_s,p95_lowest_round,p95_highest_round,failed"]
    for path, rows, clients, bodies in cases:
        run_round(path, bodies[:200], clients)
        rounds = [run_round(path, bodies, clients) for _ in range(5)]
        middle = [statistics.median(r[i] for r in rounds) for i in range(4)]
        p95 = [r[1] for r in rounds]
        lines.append(f"{path},{rows},{clients},{len(bodies)}," + ",".join(f"{v:.2f}" for v in middle) + f",{min(p95):.2f},{max(p95):.2f},{sum(r[4] for r in rounds)}")
        print(lines[-1], flush=True)
    (ROOT / "results" / "latency.csv").write_text("\n".join(lines) + "\n")
