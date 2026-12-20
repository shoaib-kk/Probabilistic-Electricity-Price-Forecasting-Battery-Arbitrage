"""Live paper-trading and RL backtest pages for the Streamlit dashboard.

Live data is published by the scheduled GitHub Actions tick to the
`live-data` branch; this module fetches it from raw.githubusercontent.com
(5-minute cache) and falls back to local files for development.
"""

from __future__ import annotations

import io
import json
import os
import pathlib

import pandas as pd
import requests
import streamlit as st

from src import viz

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent

LIVE_DATA_URL = os.environ.get(
    "LIVE_DATA_URL",
    "https://raw.githubusercontent.com/shoaib-kk/"
    "Probabilistic-Electricity-Price-Forecasting-Battery-Arbitrage/live-data",
)

# Charts (and their colors) live in src/viz.py, shared with
# scripts/report_results.py so the README figures match the dashboard.

DISCLAIMER = (
    "**Simulated paper trading only.** No real money, market participation, or "
    "battery hardware is involved. Prices are real AEMO dispatch data; every "
    "trade is hypothetical."
)


@st.cache_data(ttl=300, show_spinner=False)
def _fetch_remote(path: str) -> bytes | None:
    try:
        r = requests.get(f"{LIVE_DATA_URL}/{path}", timeout=10)
        if r.status_code == 200:
            return r.content
    except requests.RequestException:
        pass
    return None


def load_live_file(path: str) -> bytes | None:
    remote = _fetch_remote(path)
    if remote is not None:
        return remote
    local = ROOT_DIR / path
    if local.exists():
        return local.read_bytes()
    return None


def load_live_ledger() -> pd.DataFrame | None:
    raw = load_live_file("artifacts/live/ledger.csv")
    if raw is None:
        return None
    df = pd.read_csv(io.BytesIO(raw))
    # Midnight stamps are written as a bare date, so the format is mixed.
    df["interval_start"] = pd.to_datetime(df["interval_start"], format="mixed")
    return df.sort_values(["strategy", "interval_start"])


def load_meta() -> dict | None:
    raw = load_live_file("models/deployed/meta.json")
    return json.loads(raw) if raw else None


def _fmt_age(latest: pd.Timestamp) -> str:
    # Ledger stamps are NEM market time (UTC+10, no DST).
    now = pd.Timestamp.utcnow().tz_localize(None) + pd.Timedelta(hours=10)
    mins = max(0.0, (now - latest).total_seconds() / 60.0)
    return f"{mins/60:.1f} h ago" if mins >= 90 else f"{mins:.0f} min ago"


def render_live_page():
    st.title("Live Paper Trading")
    st.warning(DISCLAIMER)

    ledger = load_live_ledger()
    meta = load_meta()
    if ledger is None or ledger.empty:
        st.info(
            "No live ledger available yet. The scheduled tick publishes to the "
            "`live-data` branch every 30 minutes once deployed."
        )
        return

    primary = f"rl_seed{meta['primary_seed']}" if meta else "rl_seed0"
    if primary not in set(ledger["strategy"]):
        primary = sorted(ledger["strategy"].unique())[0]
    df_primary = ledger[ledger["strategy"] == primary]
    last = df_primary.iloc[-1]
    thr = ledger[ledger["strategy"] == "threshold"]
    thr_pnl = float(thr["cumulative_profit"].iloc[-1]) if len(thr) else float("nan")

    k = st.columns(6)
    k[0].metric("Latest interval", str(last["interval_start"])[:16],
                _fmt_age(last["interval_start"]))
    k[1].metric("Settled price", f"${last['price_mwh']:,.0f}/MWh")
    k[2].metric("Agent action", str(last["action"]).replace("_", " "))
    k[3].metric("Agent SoC", f"{last['soc'] * 100:.0f}%")
    k[4].metric("Agent live P&L", f"${last['cumulative_profit']:,.2f}")
    k[5].metric("Baseline live P&L",
                "N/A" if pd.isna(thr_pnl) else f"${thr_pnl:,.2f}",
                delta=None if pd.isna(thr_pnl)
                else f"{last['cumulative_profit'] - thr_pnl:+,.2f} agent edge")

    st.pyplot(viz.plot_live_decisions(df_primary))
    st.pyplot(viz.plot_cumulative_pnl(ledger, primary, source=None))
    st.pyplot(viz.plot_soc(df_primary))
    st.pyplot(viz.plot_daily_profile(ledger, primary, source=None))

    if meta:
        with st.expander("Deployment details"):
            st.markdown(
                f"- **Trained at (UTC):** {meta.get('trained_at_utc')}\n"
                f"- **Training data ends:** {meta.get('data_end')}\n"
                f"- **Seeds deployed:** {meta.get('seeds')} "
                f"(primary = median-validation seed {meta.get('primary_seed')})\n"
                f"- **Threshold baseline:** charge < "
                f"${meta['thresholds']['low_mwh']:.0f}/MWh, discharge > "
                f"${meta['thresholds']['high_mwh']:.0f}/MWh (train-window 30/70 pct)\n"
                f"- Battery: 100 kWh / 50 kW, 90% one-way efficiency, 1% fees, "
                f"$0.03/kWh degradation cost"
            )
    with st.expander("Recent decisions (all strategies)"):
        recent = ledger.sort_values("interval_start").groupby("strategy").tail(12)
        st.dataframe(
            recent.sort_values(["interval_start", "strategy"], ascending=False),
            width="stretch", hide_index=True,
        )


def load_backtest() -> tuple[pd.DataFrame | None, pd.DataFrame | None]:
    d = ROOT_DIR / "artifacts" / "backtest"
    summary = cum = None
    if (d / "wf_fold_summary.csv").exists():
        summary = pd.read_csv(d / "wf_fold_summary.csv",
                              parse_dates=["test_start", "test_end"])
    if (d / "wf_cumulative_pnl.csv").exists():
        cum = pd.read_csv(d / "wf_cumulative_pnl.csv", index_col=0, parse_dates=True)
    return summary, cum


def render_backtest_page():
    st.title("RL Walk-Forward Backtest")
    st.caption(
        "Each fold trains on 1 year + 30 days calibration, then trades the next "
        "90 days out-of-sample. RL results are reported across all training "
        "seeds — no cherry-picking."
    )
    summary, cum = load_backtest()
    if summary is None or summary.empty:
        st.info("No backtest artifacts found. Run `python scripts/run_backtest.py`.")
        return

    rl = summary[summary["strategy"].str.startswith("rl_seed")]
    per_seed = rl.groupby("strategy")["total_profit"].sum()
    thr_total = summary.loc[summary["strategy"] == "threshold", "total_profit"].sum()
    pf_total = summary.loc[
        summary["strategy"] == "perfect_foresight", "total_profit"
    ].sum()

    k = st.columns(4)
    k[0].metric("RL total P&L (mean ± std over seeds)",
                f"${per_seed.mean():,.0f} ± {per_seed.std():,.0f}")
    k[1].metric("Threshold baseline", f"${thr_total:,.0f}")
    k[2].metric("Perfect foresight bound", f"${pf_total:,.0f}")
    k[3].metric("RL capture of bound",
                f"{100 * per_seed.mean() / pf_total:.0f}%" if pf_total else "N/A")

    if cum is not None and not cum.empty:
        st.pyplot(viz.plot_backtest_cum(cum))
    st.pyplot(viz.plot_fold_profits(summary))

    st.subheader("Metrics by strategy (summed / averaged over folds)")
    agg = (
        summary.assign(
            group=summary["strategy"].where(
                ~summary["strategy"].str.startswith("rl_seed"), "rl (per seed)"
            )
        )
        .groupby(["group", "strategy"])
        .agg(
            total_profit=("total_profit", "sum"),
            sharpe_mean=("sharpe_daily_ann", "mean"),
            max_drawdown=("max_drawdown", "max"),
            cycles=("equivalent_cycles", "sum"),
        )
        .round(2)
    )
    st.dataframe(agg, width="stretch")
    with st.expander("Per-fold detail"):
        st.dataframe(summary.round(2), width="stretch", hide_index=True)
