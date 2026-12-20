"""Headline results from the live paper-trading ledger.

Reads the ledger the scheduled tick publishes (every strategy's decisions,
settled prices and the forecaster's q05/q50/q95 for each interval), then
writes to artifacts/report/:

    summary.csv              profit, $/kW/year, % of perfect foresight,
                             Sharpe, drawdown and cycling per strategy
    monthly.csv              the same by calendar month
    forecast_metrics.csv     coverage, width, pinball loss, error vs naive
    coverage_by_month.csv    90% range coverage per month
    results.md               the tables, ready to paste into the README
    *.png                    report figures (see src/viz.py)

The perfect-foresight bound is solved over exactly the intervals the
strategies traded, with the same costs and starting charge, so the
capture rate compares like with like.

Usage:
    python scripts/report_results.py                       # whole ledger
    python scripts/report_results.py --end 2026-11-01      # cut a window
    python scripts/report_results.py --ledger path/or/url/to/ledger.csv
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from types import SimpleNamespace

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import matplotlib

matplotlib.use("Agg")

from src import config, viz
from src.rl.metrics import (
    capture_rate,
    forecast_metrics,
    ledger_metrics,
    normalised_revenue_per_kw_year,
)
from src.rl.perfect_foresight import solve_perfect_foresight

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("report_results")

LIVE_LEDGER_URL = (
    "https://raw.githubusercontent.com/shoaib-kk/"
    "Probabilistic-Electricity-Price-Forecasting-Battery-Arbitrage/"
    "live-data/artifacts/live/ledger.csv"
)
OUT_DIR = config.REPO_ROOT / "artifacts" / "report"


def load_ledger(source: str) -> pd.DataFrame:
    df = pd.read_csv(source)
    # Midnight stamps are written as a bare date, so the format is mixed.
    df["interval_start"] = pd.to_datetime(df["interval_start"], format="mixed")
    return df.sort_values(["strategy", "interval_start"]).reset_index(drop=True)


def strategy_ledger(ledger: pd.DataFrame, name: str) -> pd.DataFrame:
    """One strategy's rows, indexed by time, P&L restarted at the window."""
    s = ledger[ledger["strategy"] == name].set_index("interval_start").sort_index()
    s = s.copy()
    s["cumulative_profit"] = s["profit"].cumsum()
    return s


def perfect_foresight(prices: pd.Series, initial_soc: float) -> pd.DataFrame:
    data = SimpleNamespace(timestamps=prices.index, prices_mwh=prices.to_numpy())
    battery = config.BatteryConfig(initial_soc=initial_soc)
    return solve_perfect_foresight(data, battery_cfg=battery)


def initial_soc_of(first_row: pd.Series) -> float:
    """Charge before the window's first decision, recovered from its row."""
    cfg = config.BatteryConfig()
    stored_delta = (
        first_row["energy_bought_kwh"] * cfg.charge_efficiency
        - first_row["energy_sold_kwh"] / cfg.discharge_efficiency
    )
    return float(first_row["soc"] - stored_delta / cfg.capacity_kwh)


def summarise(ledgers: dict[str, pd.DataFrame], pf_profit: float) -> pd.DataFrame:
    rows = []
    for name, led in ledgers.items():
        m = ledger_metrics(led)
        m["revenue_per_kw_year"] = normalised_revenue_per_kw_year(
            m["total_profit"], m["n_intervals"]
        )
        m["capture_rate"] = capture_rate(m["total_profit"], pf_profit)
        rows.append({"strategy": name, **m})
    return pd.DataFrame(rows)


def monthly_table(ledgers: dict[str, pd.DataFrame], pf: pd.DataFrame) -> pd.DataFrame:
    months = pf.index.to_period("M")
    pf_month = pf["profit"].groupby(months).sum()
    out = pd.DataFrame({"perfect_foresight": pf_month})
    for name, led in ledgers.items():
        out[name] = led["profit"].groupby(led.index.to_period("M")).sum()
    out["n_intervals"] = pf["profit"].groupby(months).size()
    rl_cols = [c for c in out.columns if str(c).startswith("rl_seed")]
    share = out[rl_cols].div(out["perfect_foresight"], axis=0)
    result = pd.DataFrame(
        {
            "month": out.index.astype(str),
            "n_intervals": out["n_intervals"].to_numpy(),
            "perfect_foresight_profit": out["perfect_foresight"].to_numpy(),
            "rl_mean_profit": out[rl_cols].mean(axis=1).to_numpy(),
            "threshold_profit": out["threshold"].to_numpy(),
            "rl_mean": share.mean(axis=1).to_numpy(),
            "rl_min": share.min(axis=1).to_numpy(),
            "rl_max": share.max(axis=1).to_numpy(),
            "threshold": (out["threshold"] / out["perfect_foresight"]).to_numpy(),
        }
    )
    return result


def pick_fan_week(primary: pd.DataFrame) -> pd.Timestamp:
    """Most recent Monday-to-Monday week with the fewest missing forecasts."""
    p = primary.set_index("interval_start")
    weeks = p["h1_q50"].groupby(p.index.to_period("W-SUN")).count()
    complete = weeks[weeks >= weeks.max()]
    if complete.empty:
        return p.index.max().normalize() - pd.Timedelta(days=7)
    return complete.index[-1].start_time


def fmt_money(v: float) -> str:
    return f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}"


def results_markdown(summary: pd.DataFrame, fc: dict, window: tuple, primary: str,
                     pf_profit: float) -> str:
    rl = summary[summary["strategy"].str.startswith("rl_seed")]
    thr = summary[summary["strategy"] == "threshold"].iloc[0]
    prim = summary[summary["strategy"] == primary].iloc[0]
    days = prim["n_intervals"] * config.DT_HOURS / 24
    lines = [
        f"Live paper trading, {window[0]:%d %b %Y} to {window[1]:%d %b %Y} "
        f"({int(prim['n_intervals']):,} traded half-hours, about {days:.0f} days). "
        f"Perfect foresight over the same intervals: {fmt_money(pf_profit)}.",
        "",
        "| Strategy | Net profit | $/kW/year | % of perfect foresight | Sharpe (daily, ann.) | Max drawdown | Full cycles |",
        "|---|---|---|---|---|---|---|",
    ]

    def row(label, r):
        return (
            f"| {label} | {fmt_money(r['total_profit'])} | "
            f"{fmt_money(r['revenue_per_kw_year'])} | {r['capture_rate']:.0%} | "
            f"{r['sharpe_daily_ann']:.2f} | {fmt_money(r['max_drawdown'])} | "
            f"{r['equivalent_cycles']:.0f} |"
        )

    lines.append(row(f"RL agent, deployed seed ({primary.replace('rl_seed', '')})", prim))
    lines.append(
        f"| RL agent, all 5 seeds (mean ± std) | "
        f"{fmt_money(rl['total_profit'].mean())} ± {rl['total_profit'].std():,.0f} | "
        f"{fmt_money(rl['revenue_per_kw_year'].mean())} | "
        f"{rl['capture_rate'].mean():.0%} | {rl['sharpe_daily_ann'].mean():.2f} | "
        f"{fmt_money(rl['max_drawdown'].mean())} | {rl['equivalent_cycles'].mean():.0f} |"
    )
    lines.append(row("Threshold rule (baseline)", thr))
    lines += [
        "",
        f"Price forecast, 30 minutes ahead ({fc['n_intervals']:,} intervals):",
        "",
        "| Measure | Model | Naive baseline |",
        "|---|---|---|",
        f"| Prices inside the 90% range | {fc['coverage']:.1%} | target 90% |",
        f"| Median width of the 90% range | ${fc['median_interval_width_mwh']:,.0f}/MWh | |",
        f"| Pinball loss (avg of q05, q50, q95) | ${fc['pinball_loss_vs_naive_mwh']:.2f}/MWh"
        f" | ${fc['naive_pinball_loss_mwh']:.2f}/MWh ({fc['pinball_skill_vs_naive']:+.0%} skill) |",
        f"| Mean absolute error of the median | ${fc['mae_median_mwh']:.2f}/MWh"
        f" | ${fc['mae_persistence_mwh']:.2f}/MWh last price ({fc['mae_skill_vs_persistence']:+.0%} skill) |",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ledger", default=LIVE_LEDGER_URL,
                        help="Path or URL of the live ledger.csv")
    parser.add_argument("--start", default=None, help="First interval (inclusive)")
    parser.add_argument("--end", default=None, help="Last interval (exclusive)")
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    args = parser.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ledger = load_ledger(args.ledger)
    if args.start:
        ledger = ledger[ledger["interval_start"] >= pd.Timestamp(args.start)]
    if args.end:
        ledger = ledger[ledger["interval_start"] < pd.Timestamp(args.end)]

    meta_path = config.DEPLOYED_DIR / "meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    primary = f"rl_seed{meta.get('primary_seed', 0)}"

    names = sorted(ledger["strategy"].unique())
    ledgers = {n: strategy_ledger(ledger, n) for n in names}
    ref = ledgers[primary]
    if not all(led.index.equals(ref.index) for led in ledgers.values()):
        raise ValueError("Strategies traded different intervals; cannot compare.")

    pf = perfect_foresight(ref["price_mwh"], initial_soc_of(ref.iloc[0]))
    pf_profit = float(pf["profit"].sum())
    summary = summarise(ledgers, pf_profit)
    pf_row = summarise({"perfect_foresight": pf}, pf_profit)
    summary = pd.concat([summary, pf_row], ignore_index=True)
    summary.to_csv(out / "summary.csv", index=False)

    monthly = monthly_table(ledgers, pf)
    monthly.to_csv(out / "monthly.csv", index=False)

    fc = forecast_metrics(ref["price_mwh"], ref["h1_q05"], ref["h1_q50"], ref["h1_q95"])
    pd.DataFrame([fc]).to_csv(out / "forecast_metrics.csv", index=False)
    ok = ref.dropna(subset=["h1_q05", "h1_q95"])
    inside = (ok["price_mwh"] >= ok["h1_q05"]) & (ok["price_mwh"] <= ok["h1_q95"])
    cov = inside.groupby(ok.index.to_period("M")).agg(["mean", "size"])
    cov = cov.rename(columns={"mean": "coverage", "size": "n"}).reset_index(names="month")
    cov["month"] = cov["month"].astype(str)
    cov.to_csv(out / "coverage_by_month.csv", index=False)

    window = (ref.index.min(), ref.index.max())
    md = results_markdown(summary, fc, window, primary, pf_profit)
    (out / "results.md").write_text(md)
    print(md)

    long = ledger.copy()
    long["cumulative_profit"] = long.groupby("strategy")["profit"].cumsum()
    primary_rows = long[long["strategy"] == primary]
    figs = {
        "cumulative_profit.png": viz.plot_cumulative_pnl(
            long, primary, perfect_foresight_total=pf_profit),
        "capture_by_month.png": viz.plot_capture_by_month(monthly),
        "daily_profile.png": viz.plot_daily_profile(long, primary),
        "forecast_coverage_by_month.png": viz.plot_coverage_by_month(
            cov, source="Source: deployed forecaster's 30-minute-ahead q05 and q95, "
            "scored against settled AEMO VIC1 prices."),
    }
    week = pick_fan_week(primary_rows)
    figs["forecast_week.png"] = viz.plot_forecast_fan(
        primary_rows, week, week + pd.Timedelta(days=7))
    for fname, fig in figs.items():
        fig.savefig(out / fname, dpi=150)
        logger.info("Wrote %s", out / fname)


if __name__ == "__main__":
    main()
