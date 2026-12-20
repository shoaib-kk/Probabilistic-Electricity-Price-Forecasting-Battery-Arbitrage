"""Strategy and forecast metrics.

Kept free of gymnasium/torch imports so the report script and the
dashboard can use them on the lightweight live install.

Trading metrics follow the conventions battery revenue benchmarks use for
the NEM: revenue normalised by power capacity ($/kW/year) and "capture
rate", the share of the perfect-foresight revenue a strategy actually
earned. Forecast metrics are the usual probabilistic ones: interval
coverage against the nominal level, interval width, pinball (quantile)
loss, and median absolute error against a persistence forecast.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src import config


def ledger_metrics(
    ledger: pd.DataFrame, capacity_kwh: float = config.BatteryConfig().capacity_kwh
) -> dict:
    """Profit, daily Sharpe, drawdown and cycling for one strategy's ledger.

    The ledger needs a DatetimeIndex and the columns profit,
    cumulative_profit, energy_bought_kwh and energy_sold_kwh.
    """
    daily = ledger["profit"].resample("D").sum()
    std = float(daily.std())
    sharpe = float(daily.mean() / std * np.sqrt(365.0)) if std > 0 else 0.0
    cum = ledger["cumulative_profit"]
    max_dd = float((cum.cummax() - cum).max())
    throughput = float(
        ledger["energy_bought_kwh"].sum() + ledger["energy_sold_kwh"].sum()
    )
    cycles = throughput / (2.0 * capacity_kwh) if capacity_kwh > 0 else 0.0
    total = float(cum.iloc[-1]) if len(cum) else 0.0
    return {
        "total_profit": total,
        "sharpe_daily_ann": sharpe,
        "max_drawdown": max_dd,
        "equivalent_cycles": cycles,
        "profit_per_cycle": total / cycles if cycles > 0 else 0.0,
        "n_intervals": int(len(ledger)),
    }


def normalised_revenue_per_kw_year(
    profit: float,
    n_intervals: int,
    power_kw: float = config.BatteryConfig().max_power_kw,
    step_hours: float = config.DT_HOURS,
) -> float:
    """Annualised net profit per kW of power capacity.

    Annualised over the intervals actually traded, so gaps in a ledger do
    not count as zero-revenue time.
    """
    days = n_intervals * step_hours / 24.0
    if days <= 0 or power_kw <= 0:
        return float("nan")
    return profit / power_kw * 365.0 / days


def capture_rate(profit: float, perfect_foresight_profit: float) -> float:
    """Share of the perfect-foresight profit earned (1.0 = 100%)."""
    if perfect_foresight_profit <= 0:
        return float("nan")
    return profit / perfect_foresight_profit


def pinball_loss(y: np.ndarray, q_pred: np.ndarray, q: float) -> float:
    """Mean pinball (quantile) loss of predictions q_pred for quantile q."""
    err = np.asarray(y, dtype=float) - np.asarray(q_pred, dtype=float)
    return float(np.mean(np.maximum(q * err, (q - 1.0) * err)))


def interval_coverage(y, lower, upper) -> float:
    y, lower, upper = (np.asarray(a, dtype=float) for a in (y, lower, upper))
    return float(np.mean((y >= lower) & (y <= upper)))


def empirical_persistence_quantiles(
    prices: pd.Series,
    quantiles: tuple[float, ...] = (0.05, 0.5, 0.95),
    window: int = 336,
    min_history: int = 48,
) -> pd.DataFrame:
    """Naive probabilistic baseline: last price + recent changes.

    For each interval t, the forecast is the previous interval's price plus
    the empirical quantiles of the 30-minute price changes seen over the
    previous `window` intervals (one week). Uses only data before t.
    Rows without a previous interval exactly 30 minutes earlier, or with
    less than `min_history` past changes, are NaN.
    """
    prices = prices.sort_index()
    step = pd.Timedelta(minutes=config.STEP_MINUTES)
    prev = prices.reindex(prices.index - step).to_numpy()
    change = pd.Series(prices.to_numpy() - prev, index=prices.index)
    out = {}
    for q in quantiles:
        # shift(1): the change into interval t is not known when forecasting t
        q_change = (
            change.shift(1).rolling(window, min_periods=min_history).quantile(q)
        )
        out[q] = prev + q_change.to_numpy()
    return pd.DataFrame(out, index=prices.index)


def forecast_metrics(
    y: pd.Series,
    q05: pd.Series,
    q50: pd.Series,
    q95: pd.Series,
    nominal: float = config.TARGET_COVERAGE,
) -> dict:
    """Probabilistic accuracy of a q05/q50/q95 forecast against actuals.

    Rows where the forecast or the actual is missing are dropped. Errors
    are in $/MWh. The persistence comparison uses the previous interval's
    actual price, only where that interval exists in `y`.
    """
    frame = pd.DataFrame({"y": y, "q05": q05, "q50": q50, "q95": q95}).dropna()
    frame = frame.sort_index()
    yy = frame["y"].to_numpy()
    pin = np.mean(
        [
            pinball_loss(yy, frame["q05"], 0.05),
            pinball_loss(yy, frame["q50"], 0.5),
            pinball_loss(yy, frame["q95"], 0.95),
        ]
    )

    base = empirical_persistence_quantiles(y.dropna())
    both = frame.join(base, how="inner").dropna()
    yb = both["y"].to_numpy()
    pin_model_b = np.mean(
        [pinball_loss(yb, both[c], q) for c, q in (("q05", .05), ("q50", .5), ("q95", .95))]
    )
    pin_base_b = np.mean(
        [pinball_loss(yb, both[q], q) for q in (0.05, 0.5, 0.95)]
    )

    step = pd.Timedelta(minutes=config.STEP_MINUTES)
    prev = y.reindex(frame.index - step).to_numpy()
    has_prev = ~np.isnan(prev)
    mae_model = float(np.mean(np.abs(yy - frame["q50"].to_numpy())[has_prev]))
    mae_persist = float(np.mean(np.abs(yy - prev)[has_prev]))

    return {
        "n_intervals": int(len(frame)),
        "nominal_coverage": nominal,
        "coverage": interval_coverage(yy, frame["q05"], frame["q95"]),
        "median_interval_width_mwh": float((frame["q95"] - frame["q05"]).median()),
        "pinball_loss_mwh": float(pin),
        "pinball_loss_vs_naive_mwh": float(pin_model_b),
        "naive_pinball_loss_mwh": float(pin_base_b),
        "pinball_skill_vs_naive": float(1.0 - pin_model_b / pin_base_b),
        "n_compared_naive": int(len(both)),
        "mae_median_mwh": mae_model,
        "mae_persistence_mwh": mae_persist,
        "mae_skill_vs_persistence": float(1.0 - mae_model / mae_persist),
        "n_compared_persistence": int(has_prev.sum()),
    }
