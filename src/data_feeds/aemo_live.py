"""Live AEMO NEM dispatch price and demand feed.

Two sources, both public AEMO data:

* NEMWEB current DispatchIS reports: one zipped MMS CSV per 5-minute
  interval, published within minutes. Used for everything since the last
  cached row, so a tick that runs hours late still sees every interval.
* The monthly "aggregated price and demand" CSVs on aemo.com.au (the same
  files the training dataset is built from). Used to backfill holes in the
  rolling cache, e.g. after an outage or a long gap between ticks.

The AEMO visualisation API this module used to call first
(visualisations.aemo.com.au) stopped resolving in November 2026, which
left the cache with a few rows per day and stalled the live loop.

Fetched rows are merged into a rolling CSV cache so the live loop always
has enough history to build features, even if an individual fetch fails.
"""

from __future__ import annotations

import io
import logging
import re
import zipfile
from pathlib import Path

import pandas as pd
import requests

from src import config

logger = logging.getLogger(__name__)

NEMWEB_DISPATCH_URL = "https://nemweb.com.au/Reports/Current/DispatchIS_Reports/"
MONTHLY_CSV_URL = (
    "https://www.aemo.com.au/aemo/data/nem/priceanddemand/"
    "PRICE_AND_DEMAND_{yyyymm}_{region}.csv"
)
HEADERS = {"User-Agent": "Mozilla/5.0 (battery-arbitrage-paper-trader)"}

CACHE_COLUMNS = ["settlement", "rrp", "demand"]
NEMWEB_MAX_FILES = 600  # ~50 hours of 5-minute files per tick
_DISPATCH_STAMP = re.compile(r"_(\d{12})_")


def _dispatch_file_stamp(href: str) -> pd.Timestamp | None:
    """Interval-end stamp from a DispatchIS file name (YYYYMMDDHHMM)."""
    m = _DISPATCH_STAMP.search(href.rsplit("/", 1)[-1])
    return pd.Timestamp(pd.to_datetime(m.group(1), format="%Y%m%d%H%M")) if m else None


def fetch_nemweb_dispatch(
    region: str = config.REGION,
    since: pd.Timestamp | None = None,
    wanted: set[pd.Timestamp] | None = None,
    max_files: int = NEMWEB_MAX_FILES,
    timeout: int = 30,
) -> pd.DataFrame:
    """Parse every DispatchIS zip newer than ``since``, plus any whose stamp
    is in ``wanted`` (holes in the cache), keeping the newest ``max_files``.

    Returns [settlement, rrp, demand]; settlement is the naive market-time
    interval END stamp. Demand comes from the DISPATCH REGIONSUM table.
    """
    listing = requests.get(NEMWEB_DISPATCH_URL, headers=HEADERS, timeout=timeout)
    listing.raise_for_status()
    hrefs = sorted(
        set(re.findall(r'href="([^"]+\.zip)"', listing.text, flags=re.IGNORECASE))
    )
    if not hrefs:
        raise ValueError("No DispatchIS zip links found on NEMWEB listing")
    if since is not None:
        wanted = wanted or set()
        hrefs = [
            h for h in hrefs
            if (stamp := _dispatch_file_stamp(h)) is None
            or stamp > since
            or stamp in wanted
        ]
    hrefs = hrefs[-max_files:]

    prices: list[dict] = []
    demand: list[dict] = []
    session = requests.Session()
    session.headers.update(HEADERS)
    for href in hrefs:
        url = href if href.startswith("http") else "https://nemweb.com.au" + href
        try:
            resp = session.get(url, timeout=timeout)
            resp.raise_for_status()
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                for name in zf.namelist():
                    raw = zf.read(name)
                    prices.extend(_parse_mms_price_rows(raw, region))
                    demand.extend(_parse_mms_demand_rows(raw, region))
        except (requests.RequestException, zipfile.BadZipFile) as exc:
            logger.warning("Skipping NEMWEB file %s: %s", url, exc)

    if not prices:
        if since is not None and not hrefs:
            return pd.DataFrame(columns=CACHE_COLUMNS)  # nothing new yet
        raise ValueError(f"No dispatch price rows parsed from NEMWEB for {region}")
    df = pd.DataFrame.from_records(prices)
    df["settlement"] = pd.to_datetime(df["settlement"])
    if demand:
        dem = pd.DataFrame.from_records(demand)
        dem["settlement"] = pd.to_datetime(dem["settlement"])
        dem = dem.drop_duplicates("settlement", keep="last")
        df = df.merge(dem, on="settlement", how="left")
    else:
        df["demand"] = float("nan")
    logger.info("NEMWEB: %d files, %d price rows", len(hrefs), len(df))
    return df.sort_values("settlement").drop_duplicates("settlement", keep="last")[
        CACHE_COLUMNS
    ]


def parse_monthly_csv(text: str, region: str = config.REGION) -> pd.DataFrame:
    """Parse an aemo.com.au PRICE_AND_DEMAND monthly CSV to cache schema."""
    df = pd.read_csv(io.StringIO(text))
    df.columns = [c.strip().upper() for c in df.columns]
    if "REGION" in df.columns:
        df = df[df["REGION"].astype(str).str.strip() == region]
    out = pd.DataFrame(
        {
            "settlement": pd.to_datetime(df["SETTLEMENTDATE"]),
            "rrp": pd.to_numeric(df["RRP"], errors="coerce"),
            "demand": pd.to_numeric(df["TOTALDEMAND"], errors="coerce"),
        }
    )
    return out.dropna(subset=["settlement", "rrp"]).sort_values("settlement")


def fetch_monthly_price_and_demand(
    months: list[str], region: str = config.REGION, timeout: int = 60
) -> pd.DataFrame:
    """Download the monthly price-and-demand CSVs for ``months`` (YYYYMM)."""
    frames = []
    for yyyymm in months:
        url = MONTHLY_CSV_URL.format(yyyymm=yyyymm, region=region)
        try:
            resp = requests.get(url, headers=HEADERS, timeout=timeout)
            resp.raise_for_status()
            frames.append(parse_monthly_csv(resp.text, region))
        except Exception as exc:  # noqa: BLE001 - one bad month must not stop the tick
            logger.warning("Monthly CSV %s unavailable: %s", url, exc)
    if not frames:
        return pd.DataFrame(columns=CACHE_COLUMNS)
    return pd.concat(frames, ignore_index=True)


def find_gaps(
    cache: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp
) -> pd.DatetimeIndex:
    """5-minute settlement stamps in (start, end] missing from the cache."""
    expected = pd.date_range(
        start.floor("5min") + pd.Timedelta(minutes=5), end.floor("5min"), freq="5min"
    )
    have = pd.DatetimeIndex(pd.to_datetime(cache["settlement"])) if len(cache) else []
    return expected.difference(have)


def _parse_mms_price_rows(raw: bytes, region: str) -> list[dict]:
    """Parse DISPATCH/PRICE data rows out of an MMS-format CSV.

    MMS files interleave header rows ('I', table schema) and data rows
    ('D'). Column positions are taken from the matching 'I' row.
    """
    rows: list[dict] = []
    columns: list[str] | None = None
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = line.split(",")
        if len(parts) < 4:
            continue
        kind, group, table = parts[0], parts[1], parts[2]
        if kind == "I" and group == "DISPATCH" and table == "PRICE":
            columns = [p.strip('"') for p in parts]
        elif kind == "D" and group == "DISPATCH" and table == "PRICE" and columns:
            row = dict(zip(columns, [p.strip('"') for p in parts]))
            if row.get("REGIONID") != region:
                continue
            # INTERVENTION rows duplicate the physical run; keep the base run.
            if row.get("INTERVENTION") not in (None, "", "0"):
                continue
            try:
                rows.append(
                    {
                        "settlement": row["SETTLEMENTDATE"],
                        "rrp": float(row["RRP"]),
                    }
                )
            except (KeyError, ValueError):
                continue
    return rows


def _parse_mms_demand_rows(raw: bytes, region: str) -> list[dict]:
    """Parse DISPATCH/REGIONSUM TOTALDEMAND rows out of an MMS-format CSV."""
    rows: list[dict] = []
    columns: list[str] | None = None
    for line in raw.decode("utf-8", errors="replace").splitlines():
        parts = line.split(",")
        if len(parts) < 4:
            continue
        kind, group, table = parts[0], parts[1], parts[2]
        if kind == "I" and group == "DISPATCH" and table == "REGIONSUM":
            columns = [p.strip('"') for p in parts]
        elif kind == "D" and group == "DISPATCH" and table == "REGIONSUM" and columns:
            row = dict(zip(columns, [p.strip('"') for p in parts]))
            if row.get("REGIONID") != region:
                continue
            if row.get("INTERVENTION") not in (None, "", "0"):
                continue
            try:
                rows.append(
                    {
                        "settlement": row["SETTLEMENTDATE"],
                        "demand": float(row["TOTALDEMAND"]),
                    }
                )
            except (KeyError, ValueError):
                continue
    return rows


def load_price_cache(path: Path = config.PRICE_CACHE_CSV) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=CACHE_COLUMNS)
    df = pd.read_csv(path, parse_dates=["settlement"])
    return df[CACHE_COLUMNS]


def save_price_cache(
    df: pd.DataFrame,
    path: Path = config.PRICE_CACHE_CSV,
    max_days: int = config.PRICE_CACHE_DAYS,
) -> None:
    df = df.sort_values("settlement").drop_duplicates("settlement", keep="last")
    cutoff = df["settlement"].max() - pd.Timedelta(days=max_days)
    df = df[df["settlement"] > cutoff]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def update_price_cache(
    path: Path = config.PRICE_CACHE_CSV,
    region: str = config.REGION,
    now: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Bring the rolling cache up to date and fill its holes.

    1. NEMWEB DispatchIS files for every interval since the newest cached
       row, plus recent holes (or the newest ``NEMWEB_MAX_FILES`` on a cold
       start).
    2. If the cache window still has holes older than two hours, the
       monthly aemo.com.au CSVs covering the window are merged in. Official
       monthly rows replace older cached rows (fixing demand that an
       earlier fallback had only forward-filled).

    Never raises on fetch failure: returns whatever the cache holds so the
    caller can decide whether it has enough data to act.
    """
    now = pd.Timestamp(now) if now is not None else pd.Timestamp(config.market_now())
    cache = load_price_cache(path)
    since = cache["settlement"].max() if len(cache) else None
    recent_holes = (
        set(find_gaps(cache, now - pd.Timedelta(minutes=5 * NEMWEB_MAX_FILES), since))
        if since is not None
        else set()
    )
    parts = [cache]

    try:
        parts.append(
            fetch_nemweb_dispatch(region=region, since=since, wanted=recent_holes)
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("NEMWEB DispatchIS fetch failed: %s", exc)

    merged = _merge(parts)
    window_start = now - pd.Timedelta(days=config.PRICE_CACHE_DAYS)
    holes = find_gaps(merged, window_start, now - pd.Timedelta(hours=2))
    if len(holes):
        months = sorted({ts.strftime("%Y%m") for ts in holes})
        logger.info(
            "Cache has %d missing 5-minute rows; backfilling from monthly CSVs %s",
            len(holes),
            months,
        )
        monthly = fetch_monthly_price_and_demand(months, region=region)
        if len(monthly):
            # Monthly rows sit between the cache and the fresh NEMWEB rows,
            # so they override old cached rows but not newer dispatch data.
            merged = _merge([cache, monthly] + parts[1:])

    if len(merged) == 0:
        return cache
    merged["demand"] = merged["demand"].ffill()
    save_price_cache(merged, path)
    return load_price_cache(path)


def _merge(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p[CACHE_COLUMNS] for p in parts if p is not None and len(p)]
    if not parts:
        return pd.DataFrame(columns=CACHE_COLUMNS)
    merged = pd.concat(parts, ignore_index=True)
    merged["settlement"] = pd.to_datetime(merged["settlement"])
    return merged.sort_values("settlement", kind="stable").drop_duplicates(
        "settlement", keep="last"
    )


def resample_to_30min(five_min: pd.DataFrame) -> pd.DataFrame:
    """5-minute settlement rows -> 30-minute intervals labelled by START.

    AEMO stamps are interval ENDS, so stamp T belongs to the 30-minute block
    starting at floor(T - 5min, 30min). Only complete blocks (6 stamps) are
    returned, so a partially elapsed half-hour never leaks into features.
    """
    df = five_min.copy()
    df["interval_start"] = (df["settlement"] - pd.Timedelta(minutes=5)).dt.floor(
        "30min"
    )
    grouped = df.groupby("interval_start").agg(
        rrp=("rrp", "mean"), demand=("demand", "mean"), n=("rrp", "size")
    )
    complete = grouped[grouped["n"] == 6].drop(columns="n")
    complete.index.name = "interval_start"
    return complete
