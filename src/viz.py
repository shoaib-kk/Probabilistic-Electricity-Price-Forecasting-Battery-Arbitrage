"""Charts shared by the dashboard and the results report.

Matplotlib only (no Streamlit), so scripts can save the same figures the
dashboard shows.

Style choices follow how NEM market and battery dashboards present this
kind of data (AEMO's NEM dashboard, Open Electricity, battery revenue
benchmarks):

- Prices are drawn as steps, because each 30-minute price holds for its
  whole interval. Times are NEM market time (AEST, UTC+10, no DST).
- Battery earnings are compared as "percent of perfect foresight" and as
  revenue per kW of power per year, the units battery benchmarks use.
- A typical day is shown as an hour-of-day profile.
- Probabilistic forecasts are a shaded 5-95% band around the median.
- Lines are named at their ends instead of in a legend box, titles say
  what the chart shows, and every figure carries a source line.

Colors follow the strategy everywhere (a validated three-slot palette,
checked for colorblind separation); text stays in neutral inks.
"""

from __future__ import annotations

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np
import pandas as pd

# Dollar signs in labels are prices, not LaTeX.
plt.rcParams["text.parse_math"] = False

# Entity colors (validated: worst colorblind pair dE 12.6, normal-vision 23.0).
C_RL = "#257de0"
C_RL_RANGE = "#cce3fd"
C_THRESHOLD = "#f47230"
C_PERFECT = "#00b894"
C_PRICE = "#3d3d3d"
C_BAND = "#b6d5f8"
INK = "#191919"
INK_2 = "#666666"
GRID_COLOR = "#e6e6e6"
ZERO_COLOR = "#9c9c9c"

SOURCE_LIVE = (
    "Source: AEMO dispatch prices, VIC1. Simulated 100 kWh / 50 kW battery, "
    "net of 1% fees and $0.03/kWh degradation. Times are AEST (NEM time)."
)


def apply_style(ax, *, y_grid: bool = True) -> None:
    ax.set_facecolor("white")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(ZERO_COLOR)
    ax.spines["bottom"].set_linewidth(0.8)
    ax.tick_params(colors=INK_2, labelsize=9, length=0)
    ax.tick_params(axis="x", length=3, color=ZERO_COLOR)
    if y_grid:
        ax.grid(True, axis="y", color=GRID_COLOR, linewidth=0.8)
    ax.grid(False, axis="x")
    ax.set_axisbelow(True)
    ax.yaxis.label.set_color(INK_2)
    ax.xaxis.label.set_color(INK_2)
    ax.yaxis.label.set_size(9)
    ax.xaxis.label.set_size(9)


def _frame(fig, title: str, subtitle: str | None, source: str | None) -> None:
    """Left-aligned title + subtitle above the plot, source line below."""
    fig.patch.set_facecolor("white")
    fig.text(0.012, 0.985, title, ha="left", va="top", fontsize=13,
             fontweight="bold", color=INK)
    if subtitle:
        fig.text(0.012, 0.925, subtitle, ha="left", va="top", fontsize=9.5,
                 color=INK_2)
    if source:
        fig.text(0.012, 0.012, source, ha="left", va="bottom", fontsize=7.5,
                 color=INK_2)


def _layout(fig, *, top: float = 0.80, bottom: float = 0.16) -> None:
    fig.subplots_adjust(left=0.075, right=0.86, top=top, bottom=bottom)


def _month_labels(months) -> list[str]:
    return [pd.Period(str(m), freq="M").strftime("%b %Y") for m in months]


def _money_axis(ax) -> None:
    ax.yaxis.set_major_formatter(
        mticker.FuncFormatter(lambda v, _: f"-${-v:,.0f}" if v < 0 else f"${v:,.0f}")
    )


def _end_label(ax, x, y_value: float, y_label: float, text: str, color: str) -> None:
    """Name a line at its right end; y_label may be nudged off y_value."""
    ax.plot([x], [y_value], marker="o", markersize=4, color=color, zorder=4,
            clip_on=False)
    ax.annotate(
        text, xy=(x, y_label), xytext=(8, 0), textcoords="offset points",
        ha="left", va="center", fontsize=9, color=INK, annotation_clip=False,
    )


def _spread_labels(values: list[float], min_gap: float) -> list[float]:
    """Nudge label y positions apart so end labels do not overlap."""
    order = np.argsort(values)
    placed = list(np.asarray(values, dtype=float))
    for a, b in zip(order[:-1], order[1:]):
        if placed[b] - placed[a] < min_gap:
            placed[b] = placed[a] + min_gap
    return placed


def _date_axis(ax, *, long_span: bool) -> None:
    if long_span:
        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    else:
        ax.xaxis.set_major_locator(mdates.DayLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%a %d %b"))


# ---------------------------------------------------------------------------
# Live paper trading


def plot_cumulative_pnl(
    ledger: pd.DataFrame,
    primary: str,
    *,
    perfect_foresight_total: float | None = None,
    title: str = "Cumulative profit from live paper trading",
    source: str | None = SOURCE_LIVE,
):
    """RL agent (deployed seed + range of all seeds) vs threshold baseline.

    `ledger` is the long live ledger (interval_start, strategy,
    cumulative_profit) already cut to the window being shown.
    """
    wide = (
        ledger.pivot_table(index="interval_start", columns="strategy",
                           values="cumulative_profit")
        .sort_index()
        .ffill()
    )
    rl_cols = [c for c in wide.columns if str(c).startswith("rl_seed")]

    fig, ax = plt.subplots(figsize=(11, 4.8))
    apply_style(ax)
    labels = []
    if rl_cols:
        ax.fill_between(wide.index, wide[rl_cols].min(axis=1),
                        wide[rl_cols].max(axis=1), color=C_RL_RANGE,
                        linewidth=0, step="post")
        if primary in wide:
            ax.plot(wide.index, wide[primary], color=C_RL, lw=2,
                    drawstyle="steps-post")
            labels.append((float(wide[primary].iloc[-1]),
                           f"RL agent ${wide[primary].iloc[-1]:,.0f}", C_RL))
        lo, hi = wide[rl_cols].iloc[-1].min(), wide[rl_cols].iloc[-1].max()
    if "threshold" in wide:
        ax.plot(wide.index, wide["threshold"], color=C_THRESHOLD, lw=2,
                drawstyle="steps-post")
        labels.append((float(wide["threshold"].iloc[-1]),
                       f"Threshold rule ${wide['threshold'].iloc[-1]:,.0f}",
                       C_THRESHOLD))
    ax.axhline(0, color=ZERO_COLOR, lw=0.8)

    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    ys = _spread_labels([v for v, _, _ in labels], span * 0.06)
    x_end = wide.index[-1]
    for (v, text, color), y in zip(labels, ys):
        _end_label(ax, x_end, v, y, text, color)
    if rl_cols:
        ax.annotate(
            f"Shaded: range of all {len(rl_cols)} trained RL seeds "
            f"(${lo:,.0f} to ${hi:,.0f})",
            xy=(0.01, 0.97), xycoords="axes fraction", ha="left", va="top",
            fontsize=8.5, color=INK_2,
        )
    _money_axis(ax)
    ax.set_ylabel("Cumulative profit")
    _date_axis(ax, long_span=(wide.index[-1] - wide.index[0]).days > 45)
    ax.margins(x=0)

    subtitle = f"RL agent shown is the deployed seed ({primary.replace('rl_seed', 'seed ')})."
    if perfect_foresight_total:
        subtitle += (
            f" With perfect knowledge of prices the same battery could have made "
            f"${perfect_foresight_total:,.0f}."
        )
    _frame(fig, title, subtitle, source)
    _layout(fig)
    return fig


def plot_capture_by_month(monthly: pd.DataFrame, *, source: str | None = SOURCE_LIVE):
    """Monthly % of perfect foresight for the RL agent and the threshold rule.

    `monthly` has columns month (Period or str), rl_mean, rl_min, rl_max,
    threshold (all as fractions of the perfect-foresight profit).
    """
    labels = _month_labels(monthly["month"])
    x = np.arange(len(monthly))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 4.6))
    apply_style(ax)
    rl = monthly["rl_mean"].to_numpy() * 100
    err = np.vstack([
        rl - monthly["rl_min"].to_numpy() * 100,
        monthly["rl_max"].to_numpy() * 100 - rl,
    ])
    ax.bar(x - width / 2 - 0.01, rl, width, color=C_RL, label="RL agent",
           edgecolor="white", linewidth=0)
    ax.errorbar(x - width / 2 - 0.01, rl, yerr=err, fmt="none", ecolor=INK_2,
                elinewidth=1, capsize=3)
    ax.bar(x + width / 2 + 0.01, monthly["threshold"].to_numpy() * 100, width,
           color=C_THRESHOLD, label="Threshold rule", linewidth=0)
    ax.axhline(0, color=ZERO_COLOR, lw=0.8)
    ax.set_xticks(x, labels)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_ylabel("Share of perfect-foresight profit")
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False,
              fontsize=9, labelcolor=INK)
    _frame(
        fig,
        "How much of the possible profit each strategy captured, by month",
        "100% would match a trader who knew every price in advance. "
        "Whiskers show the range across the 5 RL seeds; bars are the seed average.",
        source,
    )
    _layout(fig)
    return fig


def plot_forecast_fan(
    df_primary: pd.DataFrame,
    start: pd.Timestamp,
    end: pd.Timestamp,
    *,
    title: str | None = None,
    source: str | None = "Source: AEMO dispatch prices, VIC1; forecasts from the "
    "deployed LightGBM quantile model, made before each interval. Times are AEST.",
):
    """Settled price vs the 30-minute-ahead forecast band for one window."""
    w = df_primary[(df_primary["interval_start"] >= start)
                   & (df_primary["interval_start"] < end)].sort_values("interval_start")
    # Reindex to every half-hour so missing intervals show as breaks.
    grid = pd.date_range(start, end - pd.Timedelta(minutes=30), freq="30min")
    w = w.set_index("interval_start").reindex(grid).rename_axis("interval_start")
    w = w.reset_index()
    t = w["interval_start"]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    apply_style(ax)
    ax.fill_between(t, w["h1_q05"], w["h1_q95"], step="post", color=C_BAND,
                    linewidth=0)
    ax.step(t, w["h1_q50"], where="post", color=C_RL, lw=1.2)
    ax.step(t, w["price_mwh"], where="post", color=C_PRICE, lw=1.6)
    ax.axhline(0, color=ZERO_COLOR, lw=0.8)

    scored = w.dropna(subset=["price_mwh", "h1_q05", "h1_q95"])
    inside = ((scored["price_mwh"] >= scored["h1_q05"])
              & (scored["price_mwh"] <= scored["h1_q95"])).mean()
    last = scored.iloc[-1]
    x_end = last["interval_start"]
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    ends = [(float(last["price_mwh"]), "Settled price", C_PRICE),
            (float(last["h1_q50"]), "Forecast (median)", C_RL),
            (float(last["h1_q95"]), "90% forecast range", C_BAND)]
    ys = _spread_labels([v for v, _, _ in ends], span * 0.07)
    for (v, text, color), y in zip(ends, ys):
        _end_label(ax, x_end, v, y, text, color)

    ax.set_ylabel("Price ($/MWh)")
    _money_axis(ax)
    _date_axis(ax, long_span=False)
    ax.margins(x=0)
    _frame(
        fig,
        title or "VIC1 price against the forecast made 30 minutes earlier",
        f"{start:%d %b} to {(end - pd.Timedelta(minutes=30)):%d %b %Y}: "
        f"the settled price fell inside the 90% range in {inside:.0%} of intervals.",
        source,
    )
    _layout(fig)
    return fig


def plot_coverage_by_month(cov: pd.DataFrame, nominal: float = 0.9, *,
                           source: str | None = None):
    """Monthly share of prices inside the 90% forecast range vs the target.

    `cov` has columns month, coverage (fraction), n.
    """
    labels = _month_labels(cov["month"])
    x = np.arange(len(cov))
    vals = cov["coverage"].to_numpy() * 100
    fig, ax = plt.subplots(figsize=(11, 4.2))
    apply_style(ax)
    ax.axhline(nominal * 100, color=INK, lw=1)
    ax.annotate(f"Target {nominal:.0%}", (-0.45, nominal * 100),
                xytext=(0, 4), textcoords="offset points", va="bottom",
                fontsize=9, color=INK)
    ax.vlines(x, nominal * 100, vals, color=C_RL_RANGE, lw=3)
    ax.plot(x, vals, "o", color=C_RL, markersize=9, markeredgecolor="white",
            markeredgewidth=2, zorder=3)
    for xi, v, n in zip(x, vals, cov["n"]):
        above = v >= nominal * 100
        ax.annotate(f"{v:.0f}%", (xi, v), xytext=(0, 10 if above else -10),
                    textcoords="offset points", ha="center",
                    va="bottom" if above else "top", fontsize=9.5, color=INK)
    ax.set_xticks(x, [f"{lab}\n{n:,} half-hours" for lab, n in zip(labels, cov["n"])])
    lo = min(60.0, np.floor(vals.min() / 10) * 10 - 10)
    ax.set_ylim(lo, 100)
    ax.set_xlim(-0.5, len(cov) - 0.5)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.set_ylabel("Prices inside the 90% range")
    _frame(
        fig,
        "Is the forecast range as reliable as it claims?",
        "A well-calibrated 90% range should contain the settled price about 90% "
        "of the time. Coverage drifts below target as the model ages without retraining.",
        source,
    )
    _layout(fig)
    return fig


def plot_daily_profile(ledger: pd.DataFrame, primary: str, *,
                       source: str | None = SOURCE_LIVE):
    """Typical day: average price by hour (top) and average battery power
    by hour for the RL agent and threshold rule (bottom; + = discharging)."""
    d = ledger.copy()
    d["hour"] = d["interval_start"].dt.hour + d["interval_start"].dt.minute / 60
    d["net_kw"] = (d["energy_sold_kwh"] - d["energy_bought_kwh"]) / 0.5
    price = d[d["strategy"] == primary].groupby("hour")["price_mwh"].mean()

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(11, 6.4), sharex=True,
        gridspec_kw={"height_ratios": [1, 1.3], "hspace": 0.28},
    )
    for ax in (ax1, ax2):
        apply_style(ax)
    def _to_24(series):
        return pd.concat([series, pd.Series([series.iloc[-1]], index=[24.0])])

    price = _to_24(price)
    ax1.step(price.index, price.values, where="post", color=C_PRICE, lw=1.8)
    ax1.axhline(0, color=ZERO_COLOR, lw=0.8)
    ax1.set_ylabel("Average price ($/MWh)")
    _money_axis(ax1)
    ax1.set_title("Average VIC1 price", loc="left", fontsize=10, color=INK)

    ends = []
    for name, color, label in ((primary, C_RL, "RL agent"),
                               ("threshold", C_THRESHOLD, "Threshold rule")):
        prof = d[d["strategy"] == name].groupby("hour")["net_kw"].mean()
        if prof.empty:
            continue
        prof = _to_24(prof)
        ax2.step(prof.index, prof.values, where="post", color=color, lw=2)
        ends.append((float(prof.iloc[-1]), label, color))
    ax2.axhline(0, color=ZERO_COLOR, lw=0.8)
    ax2.set_ylabel("Average power (kW)")
    ax2.set_title("Average battery power  (above zero = selling to the grid, "
                  "below = charging)", loc="left", fontsize=10, color=INK)
    span = ax2.get_ylim()[1] - ax2.get_ylim()[0]
    ys = _spread_labels([v for v, _, _ in ends], span * 0.11)
    for (v, text, color), y in zip(ends, ys):
        _end_label(ax2, 24, v, y, text, color)
    ax2.set_xlim(0, 24)
    ax2.set_xticks(range(0, 25, 3), [f"{h:02d}:00" for h in range(0, 25, 3)])
    ax2.set_xlabel("Time of day (AEST)")
    _frame(
        fig,
        "A typical day: both strategies charge in the midday solar dip and sell "
        "into the evening peak",
        None,
        source,
    )
    fig.subplots_adjust(left=0.075, right=0.86, top=0.87, bottom=0.12)
    return fig


def plot_soc(df_primary: pd.DataFrame, hours: int = 48):
    cutoff = df_primary["interval_start"].max() - pd.Timedelta(hours=hours)
    w = df_primary[df_primary["interval_start"] >= cutoff]
    fig, ax = plt.subplots(figsize=(11, 2.4))
    apply_style(ax)
    ax.fill_between(w["interval_start"], 0, w["soc"] * 100, step="post",
                    color=C_RL_RANGE, linewidth=0)
    ax.step(w["interval_start"], w["soc"] * 100, where="post", color=C_RL, lw=1.8)
    ax.set_ylabel("Charge (%)")
    ax.set_ylim(0, 100)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(decimals=0))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.set_title("How full the RL agent's battery was", loc="left", fontsize=10,
                 color=INK)
    fig.tight_layout()
    return fig


def plot_live_decisions(df_primary: pd.DataFrame, hours: int = 48):
    """Recent price with the forecast band and the agent's trades marked."""
    cutoff = df_primary["interval_start"].max() - pd.Timedelta(hours=hours)
    w = df_primary[df_primary["interval_start"] >= cutoff].sort_values("interval_start")
    fig, ax = plt.subplots(figsize=(11, 4))
    apply_style(ax)
    if {"h1_q05", "h1_q95"}.issubset(w.columns) and w["h1_q05"].notna().any():
        ax.fill_between(w["interval_start"], w["h1_q05"], w["h1_q95"], step="post",
                        color=C_BAND, linewidth=0, label="90% forecast range")
    ax.step(w["interval_start"], w["price_mwh"], where="post", color=C_PRICE,
            lw=1.6, label="Settled price")
    charges = w[w["action"].str.startswith("charge")]
    discharges = w[w["action"].str.startswith("discharge")]
    ax.scatter(charges["interval_start"], charges["price_mwh"], marker="^", s=40,
               color=C_RL, edgecolor="white", linewidth=1, zorder=3,
               label="Agent charged")
    ax.scatter(discharges["interval_start"], discharges["price_mwh"], marker="v",
               s=40, color=C_THRESHOLD, edgecolor="white", linewidth=1, zorder=3,
               label="Agent sold")
    ax.axhline(0, color=ZERO_COLOR, lw=0.8)
    ax.set_ylabel("Price ($/MWh)")
    _money_axis(ax)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b\n%H:%M"))
    ax.set_title(f"VIC1 price over the last {hours} hours, with the RL agent's trades",
                 loc="left", fontsize=10, color=INK)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False,
              fontsize=9, labelcolor=INK)
    fig.tight_layout()
    return fig


# ---------------------------------------------------------------------------
# Walk-forward backtest


def plot_backtest_cum(cum: pd.DataFrame):
    rl_cols = [c for c in cum.columns if c.startswith("rl_seed")]
    fig, ax = plt.subplots(figsize=(11, 4.6))
    apply_style(ax)
    ends = []
    if rl_cols:
        ax.fill_between(cum.index, cum[rl_cols].min(axis=1), cum[rl_cols].max(axis=1),
                        color=C_RL_RANGE, linewidth=0)
        mean = cum[rl_cols].mean(axis=1)
        ax.plot(cum.index, mean, color=C_RL, lw=2)
        ends.append((float(mean.iloc[-1]), f"RL agent (seed average) ${mean.iloc[-1]:,.0f}", C_RL))
    for col, color, label in (("threshold", C_THRESHOLD, "Threshold rule"),
                              ("perfect_foresight", C_PERFECT, "Perfect foresight")):
        if col in cum:
            ax.plot(cum.index, cum[col], color=color, lw=2)
            ends.append((float(cum[col].iloc[-1]), f"{label} ${cum[col].iloc[-1]:,.0f}", color))
    ax.axhline(0, color=ZERO_COLOR, lw=0.8)
    span = ax.get_ylim()[1] - ax.get_ylim()[0]
    ys = _spread_labels([v for v, _, _ in ends], span * 0.06)
    for (v, text, color), y in zip(ends, ys):
        _end_label(ax, cum.index[-1], v, y, text, color)
    _money_axis(ax)
    ax.set_ylabel("Cumulative profit")
    _date_axis(ax, long_span=True)
    ax.margins(x=0)
    _frame(fig, "Walk-forward backtest: cumulative profit over the test windows",
           "Each 90-day test window is traded out of sample, then the windows are "
           "joined. Shaded: range across RL seeds.", None)
    _layout(fig, bottom=0.1)
    return fig


def plot_fold_profits(summary: pd.DataFrame):
    rl = summary[summary["strategy"].str.startswith("rl_seed")]
    rl_stats = rl.groupby("fold_id")["total_profit"].agg(["mean", "min", "max"])
    thr = summary[summary["strategy"] == "threshold"].set_index("fold_id")["total_profit"]
    pf = summary[summary["strategy"] == "perfect_foresight"].set_index("fold_id")["total_profit"]
    folds = rl_stats.index.to_numpy()
    width = 0.26
    fig, ax = plt.subplots(figsize=(11, 4.4))
    apply_style(ax)
    ax.bar(folds - width - 0.02, rl_stats["mean"], width, color=C_RL,
           label="RL agent", linewidth=0)
    ax.errorbar(folds - width - 0.02, rl_stats["mean"],
                yerr=[rl_stats["mean"] - rl_stats["min"], rl_stats["max"] - rl_stats["mean"]],
                fmt="none", ecolor=INK_2, elinewidth=1, capsize=3)
    ax.bar(folds, thr.reindex(folds), width, color=C_THRESHOLD,
           label="Threshold rule", linewidth=0)
    ax.bar(folds + width + 0.02, pf.reindex(folds), width, color=C_PERFECT,
           label="Perfect foresight", linewidth=0)
    ax.axhline(0, color=ZERO_COLOR, lw=0.8)
    ax.set_xlabel("Test window")
    _money_axis(ax)
    ax.set_ylabel("Profit in the test window")
    ax.set_xticks(folds)
    ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False,
              fontsize=9, labelcolor=INK)
    _frame(fig, "Profit in each walk-forward test window",
           "Whiskers show the range across RL seeds.", None)
    _layout(fig, bottom=0.12)
    return fig
