"""Ask a running service for one prediction. Standard library only: python pipeline/smoke_test.py URL KEY"""

import json
import sys
import urllib.request

CUSTOMER = {"limit_bal": 50000, "repay_status": [2, 2, 0, 0, 0, 0], "bill_amt": [48000, 47200, 45100, 43900, 42000, 40500],
            "pay_amt": [0, 1500, 1800, 1700, 1600, 1500]}

if __name__ == "__main__":
    url, key = sys.argv[1:]
    urllib.request.urlopen(url + "/ready", timeout=10)
    request = urllib.request.Request(url + "/predict", json.dumps(CUSTOMER).encode(),
                                     {"Content-Type": "application/json", "X-API-Key": key})
    with urllib.request.urlopen(request, timeout=10) as response:
        answer = json.load(response)
    print(answer)
    assert 0 <= answer["probability"] <= 1 and answer["decision"] in ("review", "no_review")
