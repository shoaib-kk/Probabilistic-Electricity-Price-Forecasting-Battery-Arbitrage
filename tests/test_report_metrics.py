"""Checks for the reporting metrics (no gymnasium/torch needed)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.rl.metrics import (
    capture_rate,
    empirical_persistence_quantiles,
    forecast_metrics,
    interval_coverage,
    normalised_revenue_per_kw_year,
    pinball_loss,
)
from src.rl.perfect_foresight import solve_perfect_foresight


def test_pinball_loss_matches_definition():
    y = np.array([10.0, 0.0])
    # under-forecast by 10 costs q*10; over-forecast by 5 costs (1-q)*5
    assert pinball_loss(y, [0.0, 5.0], 0.9) == pytest.approx((0.9 * 10 + 0.1 * 5) / 2)


def test_interval_coverage_counts_edges_as_inside():
    assert interval_coverage([1, 2, 5], [1, 0, 0], [3, 2, 4]) == pytest.approx(2 / 3)


def test_normalised_revenue_annualises_over_traded_intervals():
    # $10 over 48 half-hours (1 day) on a 50 kW battery = 10/50*365 $/kW/yr
    assert normalised_revenue_per_kw_year(10.0, 48, power_kw=50.0) == pytest.approx(73.0)


def test_capture_rate_undefined_without_positive_bound():
    assert capture_rate(5.0, 20.0) == pytest.approx(0.25)
    assert np.isnan(capture_rate(5.0, 0.0))


def test_naive_quantiles_use_only_past_changes():
    idx = pd.date_range("2026-01-01", periods=200, freq="30min")
    prices = pd.Series(np.arange(200, dtype=float), index=idx)
    prices.iloc[150] = 1000.0  # a spike must not leak into its own forecast
    q = empirical_persistence_quantiles(prices, window=48, min_history=10)
    assert q.loc[idx[150], 0.95] == pytest.approx(prices.iloc[149] + 1.0)


def test_forecast_metrics_perfect_forecast():
    idx = pd.date_range("2026-01-01", periods=400, freq="30min")
    y = pd.Series(np.sin(np.arange(400) / 5.0) * 50 + 60, index=idx)
    m = forecast_metrics(y, y - 1, y, y + 1)
    assert m["coverage"] == 1.0
    assert m["mae_median_mwh"] == 0.0
    assert m["pinball_skill_vs_naive"] > 0.5


def test_perfect_foresight_runs_without_gym_objects():
    idx = pd.date_range("2026-01-01", periods=4, freq="30min")
    data = SimpleNamespace(timestamps=idx, prices_mwh=np.array([0.0, 0.0, 500.0, 500.0]))
    ledger = solve_perfect_foresight(data)
    assert ledger["profit"].sum() > 0
