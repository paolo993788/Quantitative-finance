"""Tests of VaR and ES forecasts against known values and simulated data."""

import numpy as np
import pandas as pd
import pytest

from quant_engine.risk import backtesting
from quant_engine.risk.measures import normal_var_es


def test_kupiec_known_case():
    hits = np.zeros(250, dtype=bool)
    hits[:5] = True
    res = backtesting.kupiec_pof(hits, 0.01)
    expected_lr = -2 * (
        245 * np.log(0.99) + 5 * np.log(0.01) - 245 * np.log(0.98) - 5 * np.log(0.02)
    )
    assert res["lr"] == pytest.approx(expected_lr, rel=1e-12)
    assert backtesting.kupiec_pof(np.zeros(250, dtype=bool), 0.01)["lr"] == pytest.approx(
        -2 * 250 * np.log(0.99)
    )


def test_christoffersen_known_case():
    # Transitions: 5 from no exception to none, 2 to an exception, 2 back from one, 2 to another.
    hits = [0, 0, 0, 1, 1, 1, 0, 0, 0, 0, 1, 0]
    res = backtesting.christoffersen_independence(hits)
    assert (res["pi01"], res["pi11"]) == (pytest.approx(2 / 7), 0.5)
    free = 5 * np.log(5 / 7) + 2 * np.log(2 / 7) + 4 * np.log(1 / 2)
    expected_lr = -2 * (7 * np.log(7 / 11) + 4 * np.log(4 / 11) - free)
    assert res["lr"] == pytest.approx(expected_lr, rel=1e-12)
    joint = backtesting.conditional_coverage(hits, 0.25)
    lr = backtesting.kupiec_pof(hits, 0.25)["lr"] + expected_lr
    assert joint == pytest.approx({"lr": lr, "p_value": np.exp(-lr / 2)})  # chi-squared, 2 d.o.f.


def test_christoffersen_detects_clustering():
    clustered = np.zeros(1000, dtype=bool)
    clustered[100:110] = True
    assert backtesting.christoffersen_independence(clustered)["p_value"] < 1e-6
    rng = np.random.default_rng(0)
    independent = rng.random(5000) < 0.02
    assert backtesting.christoffersen_independence(independent)["p_value"] > 0.01


def test_traffic_light_zones():
    assert [backtesting.basel_traffic_light(k) for k in (0, 4, 5, 9, 10)] == [
        "green",
        "green",
        "yellow",
        "yellow",
        "red",
    ]


def test_z2_is_centred_under_correct_model():
    rng = np.random.default_rng(1)
    losses = rng.standard_normal(400_000)
    var, es = normal_var_es(0.0, 1.0, 0.025)
    z2 = backtesting.acerbi_szekely_z2(
        losses, np.full_like(losses, var), np.full_like(losses, es), 0.025
    )
    assert abs(z2) < 0.03  # standard deviation of Z2 is about 0.012 here
    too_low = backtesting.acerbi_szekely_z2(
        1.5 * losses, np.full_like(losses, var), np.full_like(losses, es), 0.025
    )
    assert too_low > 0.7


def test_table_and_yearly_counts_of_the_exceptions():
    dates = pd.bdate_range("2023-12-27", periods=6)  # three days in 2023 and three in 2024
    returns = pd.Series([-3.0, 1.0, -1.0, -3.0, -3.0, 2.0], index=dates)
    var = pd.DataFrame({"low": 0.5, "high": 2.0, "late": [np.nan, 9, 9, 9, 9, 9]}, index=dates)
    years = backtesting.exceptions_by_year(returns, var)
    assert years.to_dict("list") == {"low": [2, 2], "high": [1, 2], "late": [0, 0]}
    table = backtesting.backtest_table(returns, var, 0.01)
    assert table["exceptions"].tolist() == [4, 3, 0] and table["observations"].tolist() == [6, 6, 5]
    hits = -returns > 2.0
    assert table.loc["high", "Kupiec p"] == backtesting.kupiec_pof(hits, 0.01)["p_value"]
    joint = backtesting.conditional_coverage(hits, 0.01)
    assert table.loc["high", "cond. coverage p"] == joint["p_value"]
