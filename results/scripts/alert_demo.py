"""
Make alerts fire for real and watch them resolve. Runs on the host, standard library only.

    python results/scripts/alert_demo.py          needs the services running and API_KEY set
"""

import csv
import json
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMETHEUS = "http://127.0.0.1:29090"
POINTER = ROOT / "models" / "CURRENT"
ROWS = []


def compose(*arguments, wait=True):
    """Run docker compose in the project folder."""
    process = subprocess.Popen(["docker", "compose", *arguments], cwd=ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if wait and process.wait():
        raise RuntimeError(f"docker compose {arguments} failed")
    return process


def states() -> dict:
    """Current state of every active alert, with the drifting feature in brackets."""
    with urllib.request.urlopen(PROMETHEUS + "/api/v1/alerts", timeout=5) as response:
        alerts = json.load(response)["data"]["alerts"]
    return {a["labels"]["alertname"] + (f"[{a['labels']['feature']}]" if "feature" in a["labels"] else ""): a["state"] for a in alerts}


class Scenario:
    """Records every change of alert state, in seconds since the scenario began."""

    def __init__(self, name):
        self.name, self.start, self.last = name, time.monotonic(), states()

    def note(self, text):
        ROWS.append([self.name, f"{time.monotonic() - self.start:.0f}", text])
        print(*ROWS[-1], sep=" | ", flush=True)

    def wait(self, condition, limit=300):
        """Poll once a second until condition(states) holds."""
        end = time.monotonic() + limit
        while time.monotonic() < end:
            now = states()
            for alert in sorted(now.keys() | self.last.keys()):
                if now.get(alert) != self.last.get(alert):
                    self.note(f"{alert}: {self.last.get(alert, 'inactive')} -> {now.get(alert, 'resolved')}")
            self.last = now
            if condition(now):
                return
            time.sleep(1)
        self.note("TIME LIMIT REACHED")


def traffic(seconds, shift="none"):
    """Background traffic from a container."""
    return compose("run", "--rm", "pipeline", "python", "-m", "pipeline.simulate_traffic", "--seconds", str(seconds), "--shift", shift, wait=False)


def screenshot(name):
    """Picture of the dashboard."""
    subprocess.run([shutil.which("bash"), str(ROOT / "results/scripts/screenshot.sh"), "grafana", name], check=False)


if __name__ == "__main__":
    s = Scenario("normal traffic")
    traffic(75).wait()
    s.wait(lambda now: True)
    s.note(f"75 s of test customers sent; active alerts: {states() or 'none'}")
    screenshot("grafana_normal")

    s = Scenario("API stopped")
    compose("stop", "api")
    s.note("api container stopped")
    s.wait(lambda now: now.get("ApiDown") == "firing")
    screenshot("grafana_api_down")
    compose("start", "api")
    s.note("api container started")
    s.wait(lambda now: "ApiDown" not in now)

    s = Scenario("model missing")
    good = POINTER.read_text()
    try:
        POINTER.write_text("missing")
        compose("restart", "api")
        s.note("api restarted with a pointer to a release that does not exist")
        sender = traffic(100)
        s.wait(lambda now: now.get("ModelNotLoaded") == "firing" and now.get("HighErrorRate") == "firing")
    finally:
        POINTER.write_text(good)
    compose("restart", "api")
    s.note("pointer restored, api restarted")
    s.wait(lambda now: not {"ModelNotLoaded", "HighErrorRate"} & set(now))
    sender.wait()

    s = Scenario("bills x 1.5 (simulated)")
    sender = traffic(75, "bills")
    s.wait(lambda now: now.get("DataDrift[usage_1]") == "firing")
    sender.wait()
    s.wait(lambda now: True)
    screenshot("grafana_drift")
    s.note("back to normal traffic")
    sender = traffic(60)
    s.wait(lambda now: not any(a.startswith("DataDrift") for a in now))
    sender.wait()
    screenshot("grafana_after")

    with open(ROOT / "results" / "alerts.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([["scenario", "seconds", "event"], *ROWS])
