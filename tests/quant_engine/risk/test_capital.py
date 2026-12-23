"""Regulatory multipliers, period of stress and capital charge."""

import numpy as np
import pandas as pd
import pytest

from quant_engine.risk import capital, measures


def stressed_returns() -> pd.Series:
    """Twelve years of normal returns with a year of four times the volatility."""
    dates = pd.bdate_range("2010-01-01", periods=3000)
    returns = pd.Series(np.random.default_rng(3).normal(0, 0.5, 3000), index=dates)
    returns.iloc[2000:2250] *= 4.0
    return returns


def test_multipliers_by_zone():
    counts = (0, 4, 5, 9, 10, 15)
    assert [capital.frtb_multiplier(k) for k in counts] == [1.5, 1.5, 1.70, 1.92, 2.0, 2.0]
    assert [capital.basel25_multiplier(k) for k in (4, 5, 7, 12)] == [3.0, 3.40, 3.65, 4.0]


def test_the_year_of_stress_is_found():
    returns = stressed_returns()
    stress = capital.stressed_period(returns)
    assert returns.index[1900] <= stress["start"] <= returns.index[2050]
    calm = measures.rolling_var_es(returns.iloc[:1500], 250, 0.025, horizon=10)["es"].median()
    assert stress["es"] > 3 * calm and stress["es"] >= stress["var"]
    window = measures.overlapping_returns(returns, 10).loc[stress["start"] : stress["end"]]
    assert len(window) == 250
    expected = measures.historical_var_es(window, 0.025)
    assert (stress["var"], stress["es"]) == pytest.approx(expected)


def test_measures_that_drive_the_capital():
    returns = stressed_returns()
    table = capital.risk_measures(returns)
    assert table["stressed es"].max() == capital.stressed_period(returns)["es"]
    for name in ("es", "var"):  # the stress is the largest value so far
        assert table[f"stressed {name}"].dropna().is_monotonic_increasing
        assert (table[f"stressed {name}"] >= table[name])[table[name].notna()].all()
    last = measures.historical_var_es(returns.iloc[-250:], 0.01)[0]
    assert table["var"].iloc[-1] == pytest.approx(10**0.5 * last)


def test_capital_charge_takes_the_larger_term():
    assert capital.capital_charge(pd.Series(np.full(60, 1.0)), 1.5) == pytest.approx(1.5)
    latest = pd.Series(np.r_[np.full(59, 1.0), 10.0, np.nan])
    assert capital.capital_charge(latest, 1.5) == 10.0
