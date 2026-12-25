"""Run under Task Scheduler or a self-hosted Actions runner with durable disk."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--name", default="minibench")
p.add_argument("--submit", action="store_true")
p.add_argument("--limit", type=int, default=10)
a = p.parse_args()
state = os.environ.get("BOT_STATE_DIR")
if not state or not Path(state).is_absolute():
    raise SystemExit("BOT_STATE_DIR must be an absolute durable directory")
Path(state).mkdir(parents=True, exist_ok=True)
db = str(Path(state) / "live.sqlite")
base = [sys.executable, "main.py", "--db", db, "--mode", "ai"]
subprocess.run(base + ["init"], check=True)
subprocess.run(base + ["update-resolutions"], check=True)
subprocess.run(
    base
    + [
        "tournament",
        "--name",
        a.name,
        "--limit",
        str(a.limit),
        "--submit" if a.submit else "--dry-run",
    ],
    check=True,
)
