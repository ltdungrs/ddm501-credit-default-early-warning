"""
Send test-set customers to the running API, for demos.

    python -m pipeline.simulate_traffic --seconds 120
    python -m pipeline.simulate_traffic --seconds 120 --shift bills       (made-up shift: every bill x 1.5)
"""

import argparse
import json
import os
import time
import urllib.error
import urllib.request

import numpy as np

from pipeline import ingest


def to_json(row, shift: str) -> dict:
    """One customer in the format of the API, optionally with a made-up shift."""
    v = [float(x) for x in row]
    factor = 1.5 if shift == "bills" else 1.0
    status = [int(x) for x in v[1:7]]
    if shift == "late":
        status[0] = min(max(status[0], 0) + 1, 9)
    return {"limit_bal": v[0], "repay_status": status, "bill_amt": [factor * x for x in v[7:13]], "pay_amt": v[13:19]}


def main() -> None:
    """Send requests at a steady rate and count the answers."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seconds", type=float, default=60)
    parser.add_argument("--rate", type=float, default=40, help="requests per second")
    parser.add_argument("--shift", choices=["none", "bills", "late"], default="none")
    args = parser.parse_args()

    raw = ingest.raw_matrix(ingest.split(ingest.load())[1])
    rng, answers = np.random.default_rng(), {}
    end = time.monotonic() + args.seconds
    while (now := time.monotonic()) < end:
        body = json.dumps(to_json(raw[rng.integers(len(raw))], args.shift)).encode()
        request = urllib.request.Request(os.environ["API_URL"] + "/predict", body, {
            "Content-Type": "application/json", "X-API-Key": os.environ["API_KEY"]})
        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                outcome = response.status
        except urllib.error.HTTPError as error:
            outcome = error.code
        except OSError:
            outcome = "no connection"
        answers[outcome] = answers.get(outcome, 0) + 1
        time.sleep(max(0, now + 1 / args.rate - time.monotonic()))
    print("answers:", answers)


if __name__ == "__main__":
    main()
