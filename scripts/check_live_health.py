"""Fail (exit 1) when the live loop is unhealthy, so GitHub flags the run.

Runs after the ledger is published, so a failing check never loses data.
Usage: python scripts/check_live_health.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config


def main() -> int:
    path = config.HEALTH_JSON
    if not path.exists():
        print(f"::error::{path} missing: the tick did not record its health")
        return 1
    health = json.loads(path.read_text())
    if health.get("healthy"):
        print("Live loop healthy:", json.dumps(health))
        return 0
    for problem in health.get("problems", []):
        print(f"::error::Live loop unhealthy: {problem}")
    return 1


if __name__ == "__main__":
    sys.exit(main())
