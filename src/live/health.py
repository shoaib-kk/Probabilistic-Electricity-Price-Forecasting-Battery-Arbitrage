"""Health record for the live loop.

Every tick used to report success even while the loop had silently stopped
trading (Nov 2026: the price feed died and every strategy held for weeks).
The tick now writes artifacts/live/health.json, and the workflow fails on
it after publishing, so GitHub flags a stalled loop by email.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from src import config
from src.live.state import load_state


def build_health(
    summary: dict,
    previous: dict | None = None,
    last_processed: str | None = None,
    now: pd.Timestamp | None = None,
) -> dict:
    now = pd.Timestamp(now) if now is not None else pd.Timestamp(config.market_now())
    previous = previous or {}
    problems: list[str] = []

    if last_processed:
        # last_processed is an interval START; it settles 30 minutes later.
        settled_at = pd.Timestamp(last_processed) + pd.Timedelta(minutes=30)
        stale_hours = round((now - settled_at).total_seconds() / 3600, 2)
    else:
        stale_hours = None
    if stale_hours is None or stale_hours > config.MAX_STALE_HOURS:
        problems.append(
            f"newest settled interval is {stale_hours} h old "
            f"(limit {config.MAX_STALE_HOURS} h): the price feed is not updating"
        )

    if "rl_acted_latest" in summary:
        rl_acted = bool(summary["rl_acted_latest"])
    else:  # no new intervals this tick: keep the last known value
        rl_acted = previous.get("rl_acted_latest", True)
    if not rl_acted:
        problems.append(
            "the RL agents had no complete feature window for the newest "
            "interval, so they were forced to hold"
        )

    if summary.get("status") not in ("ok", "up_to_date"):
        problems.append(f"tick status was {summary.get('status')!r}")

    return {
        "checked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": summary.get("status"),
        "last_processed": last_processed,
        "stale_hours": stale_hours,
        "rl_acted_latest": rl_acted,
        "intervals_processed": summary.get("intervals_processed", 0),
        "healthy": not problems,
        "problems": problems,
    }


def write_health(summary: dict, path: Path = config.HEALTH_JSON) -> dict:
    previous = json.loads(Path(path).read_text()) if Path(path).exists() else None
    state = load_state()
    health = build_health(summary, previous, state.get("last_processed"))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(health, indent=2))
    return health
