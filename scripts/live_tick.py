"""Entry point for the scheduled live paper-trading tick.

Usage: python scripts/live_tick.py
Exit code 0 even on fetch failures (the next tick catches up), so the
ledger is always published; non-zero only for unexpected errors. Whether
the loop is actually healthy is written to artifacts/live/health.json and
checked by scripts/check_live_health.py after publishing.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

from src.live.decision_loop import run_tick
from src.live.health import write_health


def main() -> int:
    summary = run_tick()
    print(summary)
    health = write_health(summary)
    print(health)
    return 0


if __name__ == "__main__":
    sys.exit(main())
