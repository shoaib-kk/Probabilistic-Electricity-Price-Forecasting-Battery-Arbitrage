"""Tests for the live loop's data feed, gap handling and health check.

No network: NEMWEB and the monthly CSVs are replaced with fixtures.
"""

import io
import zipfile

import numpy as np
import pandas as pd
import pytest

from src import config
from src.data_feeds import aemo_live as A
from src.live import decision_loop as D
from src.live.health import build_health


# --- fixtures ---------------------------------------------------------------


def dispatch_csv(stamp: pd.Timestamp, rrp: float, demand: float) -> bytes:
    s = stamp.strftime("%Y/%m/%d %H:%M:%S")
    return (
        "C,NEMP.WORLD,DISPATCHIS,AEMO,PUBLIC\n"
        "I,DISPATCH,PRICE,5,SETTLEMENTDATE,RUNNO,REGIONID,INTERVENTION,RRP\n"
        f'D,DISPATCH,PRICE,5,"{s}",1,VIC1,0,{rrp}\n'
        f'D,DISPATCH,PRICE,5,"{s}",1,NSW1,0,999\n'
        "I,DISPATCH,REGIONSUM,9,SETTLEMENTDATE,RUNNO,REGIONID,DISPATCHINTERVAL,"
        "INTERVENTION,TOTALDEMAND\n"
        f'D,DISPATCH,REGIONSUM,9,"{s}",1,VIC1,1,0,{demand}\n'
        f'D,DISPATCH,REGIONSUM,9,"{s}",1,VIC1,1,1,1.0\n'
    ).encode()


def zipped(raw: bytes) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("x.CSV", raw)
    return buf.getvalue()


def file_name(stamp: pd.Timestamp) -> str:
    return f"PUBLIC_DISPATCHIS_{stamp:%Y%m%d%H%M}_0000000123456789.zip"


class FakeResponse:
    def __init__(self, text: str = "", content: bytes = b""):
        self.text = text
        self.content = content

    def raise_for_status(self):
        pass


def fake_nemweb(stamps):
    """requests.get / Session.get stand-ins serving one zip per stamp."""
    files = {file_name(t): zipped(dispatch_csv(t, 50.0 + i, 5000.0 + i))
             for i, t in enumerate(stamps)}
    listing = "".join(
        f'<a href="/Reports/CURRENT/DispatchIS_Reports/{n}">{n}</a>' for n in files
    )
    requested: list[str] = []

    def get(url, *args, **kwargs):
        if url == A.NEMWEB_DISPATCH_URL:
            return FakeResponse(text=listing)
        name = url.rsplit("/", 1)[-1]
        requested.append(name)
        return FakeResponse(content=files[name])

    return get, requested


def market_5min(start: str, periods: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    stamps = pd.date_range(start, periods=periods, freq="5min")
    hours = stamps.hour + stamps.minute / 60
    rrp = 80 + 60 * np.sin(2 * np.pi * (hours - 18) / 24) + rng.normal(0, 10, periods)
    demand = 5500 + 800 * np.sin(2 * np.pi * (hours - 18) / 24)
    return pd.DataFrame({"settlement": stamps, "rrp": rrp, "demand": demand})


# --- parsing ----------------------------------------------------------------


def test_demand_parser_keeps_base_run_for_region():
    t = pd.Timestamp("2026-12-20 08:00")
    rows = A._parse_mms_demand_rows(dispatch_csv(t, 60.0, 5123.4), "VIC1")
    assert rows == [{"settlement": "2026/12/20 08:00:00", "demand": 5123.4}]


def test_monthly_csv_parser():
    text = (
        "REGION,SETTLEMENTDATE,TOTALDEMAND,RRP,PERIODTYPE\n"
        "VIC1,2026/12/01 00:05:00,4800.5,71.2,TRADE\n"
        "VIC1,2026/12/01 00:10:00,4790.1,69.9,TRADE\n"
    )
    df = A.parse_monthly_csv(text, "VIC1")
    assert list(df.columns) == ["settlement", "rrp", "demand"]
    assert df["settlement"].iloc[0] == pd.Timestamp("2026-12-01 00:05")
    assert df["demand"].iloc[1] == pytest.approx(4790.1)


def test_nemweb_fetches_only_new_or_missing_files(monkeypatch):
    stamps = pd.date_range("2026-12-20 07:05", periods=6, freq="5min")
    get, requested = fake_nemweb(stamps)
    monkeypatch.setattr(A.requests, "get", get)
    monkeypatch.setattr(A.requests.Session, "get", lambda self, url, **kw: get(url))

    since = stamps[3]
    wanted = {stamps[1]}
    df = A.fetch_nemweb_dispatch("VIC1", since=since, wanted=wanted)
    assert sorted(requested) == sorted(file_name(t) for t in [stamps[1], stamps[4], stamps[5]])
    assert list(df["settlement"]) == [stamps[1], stamps[4], stamps[5]]
    assert df["demand"].notna().all()  # demand comes from REGIONSUM now


# --- cache update -----------------------------------------------------------


def test_update_fills_holes_from_monthly_and_fixes_frozen_demand(tmp_path, monkeypatch):
    now = pd.Timestamp("2026-12-20 08:00")
    truth = market_5min("2026-12-05 00:05", 16 * 288)
    truth = truth[truth["settlement"] <= now]
    # The cache the stalled loop left behind: a few rows a day, demand frozen.
    stale = truth.iloc[::36].copy()
    stale["demand"] = 4901.84
    cache_path = tmp_path / "price_cache.csv"
    stale.to_csv(cache_path, index=False)

    monkeypatch.setattr(A, "fetch_nemweb_dispatch", lambda **kw: truth.tail(12).copy())
    asked = {}

    def monthly(months, region):
        asked["months"] = months
        return truth[truth["settlement"] <= now - pd.Timedelta(hours=1)].copy()

    monkeypatch.setattr(A, "fetch_monthly_price_and_demand", monthly)
    out = A.update_price_cache(cache_path, "VIC1", now=now)

    assert asked["months"] == ["202612"]
    window = out[out["settlement"] > now - pd.Timedelta(days=config.PRICE_CACHE_DAYS)]
    assert len(A.find_gaps(window, now - pd.Timedelta(days=13), now)) == 0
    assert (out["demand"] == 4901.84).sum() == 0


def test_update_survives_feed_failures(tmp_path, monkeypatch):
    cache = market_5min("2026-12-19 00:05", 24)
    cache_path = tmp_path / "price_cache.csv"
    cache.to_csv(cache_path, index=False)

    def boom(**kw):
        raise ConnectionError("offline")

    monkeypatch.setattr(A, "fetch_nemweb_dispatch", boom)
    monkeypatch.setattr(A, "fetch_monthly_price_and_demand", lambda *a, **k: pd.DataFrame())
    out = A.update_price_cache(cache_path, "VIC1", now=pd.Timestamp("2026-12-20 08:00"))
    assert len(out) == len(cache)


# --- market frame -----------------------------------------------------------


def test_market_frame_is_regular_and_marks_holes():
    five = market_5min("2026-12-10 00:05", 48 * 6)  # one day
    short_hole = (five["settlement"] > "2026-12-10 03:00") & (five["settlement"] <= "2026-12-10 04:00")
    long_hole = (five["settlement"] > "2026-12-10 10:00") & (five["settlement"] <= "2026-12-10 16:00")
    df = D.build_market_frame(five[~short_hole & ~long_hole], pd.DataFrame())

    assert (df.index.to_series().diff().dropna() == pd.Timedelta("30min")).all()
    assert not df.loc["2026-12-10 03:00", "observed"]
    assert pd.notna(df.loc["2026-12-10 03:00", "rrp"])  # short hole: filled for features
    assert df.loc["2026-12-10 12:00", ["rrp"]].isna().all()  # long hole stays missing
    assert df["observed"].sum() == 48 - 2 - 12


# --- full tick with the deployed models ------------------------------------


def run_tick_on(prices: pd.DataFrame, tmp_path, monkeypatch, last_processed=None):
    state_path = tmp_path / "state.json"
    ledger_path = tmp_path / "ledger.csv"
    from src.live import ledger, state

    monkeypatch.setattr(D, "update_price_cache", lambda: prices)
    monkeypatch.setattr(D, "update_weather_cache", lambda: pd.DataFrame())
    monkeypatch.setattr(
        D, "load_state",
        lambda strategy_names: state.load_state(state_path, strategy_names),
    )
    monkeypatch.setattr(D, "save_state", lambda st: state.save_state(st, state_path))
    monkeypatch.setattr(D, "append_rows", lambda rows: ledger.append_rows(rows, ledger_path))
    if last_processed is not None:
        st = state.default_state(["rl_seed0", "rl_seed1", "rl_seed2", "rl_seed3", "rl_seed4", "threshold"])
        st["last_processed"] = last_processed
        state.save_state(st, state_path)
    summary = D.run_tick()
    return summary, pd.read_csv(ledger_path)


def test_tick_trades_with_full_history(tmp_path, monkeypatch):
    prices = market_5min("2026-12-06 00:05", 14 * 288)
    summary, ledger = run_tick_on(prices, tmp_path, monkeypatch, "2026-12-19 12:00:00")
    assert summary["status"] == "ok"
    assert summary["rl_acted_latest"] is True
    assert summary["rl_intervals_without_features"] == 0
    assert ledger["h1_q50"].notna().all()
    assert (ledger["action"] != "hold").any()


def test_threshold_keeps_trading_when_rl_lacks_features(tmp_path, monkeypatch):
    prices = market_5min("2026-12-17 00:05", 3 * 288)  # under 7 days of history
    # Cheap prices on the last day so the rule should charge.
    prices.loc[prices["settlement"] > "2026-12-19 12:00", "rrp"] = -20.0
    summary, ledger = run_tick_on(prices, tmp_path, monkeypatch, "2026-12-19 12:00:00")
    assert summary["rl_acted_latest"] is False
    rl = ledger[ledger["strategy"].str.startswith("rl_")]
    assert (rl["action"] == "hold").all()
    rule = ledger[ledger["strategy"] == "threshold"]
    assert rule["action"].str.startswith("charge").any()


# --- health -----------------------------------------------------------------


NOW = pd.Timestamp("2026-12-20 08:00")


def test_health_ok():
    h = build_health(
        {"status": "ok", "rl_acted_latest": True, "intervals_processed": 2},
        last_processed="2026-12-20 07:00:00", now=NOW,
    )
    assert h["healthy"] and h["stale_hours"] == 0.5


def test_health_flags_stale_prices():
    h = build_health({"status": "up_to_date"}, {"rl_acted_latest": True},
                     last_processed="2026-12-19 07:00:00", now=NOW)
    assert not h["healthy"]
    assert "not updating" in h["problems"][0]


def test_health_flags_blind_rl_and_carries_it_over():
    h = build_health({"status": "ok", "rl_acted_latest": False},
                     last_processed="2026-12-20 07:00:00", now=NOW)
    assert not h["healthy"]
    h2 = build_health({"status": "up_to_date"}, h,
                      last_processed="2026-12-20 07:00:00", now=NOW)
    assert not h2["healthy"]
