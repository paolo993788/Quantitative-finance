"""Forecasts of the yield curve: no data from the future, and measures of their accuracy."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quant_engine.rates import forecasting
from quant_engine.rates.nelson_siegel import ns_loadings

MATURITIES = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])


def simulated_yields(months: int, seed: int) -> pd.DataFrame:
    """Yields of a Nelson-Siegel model whose factors return to their means, with small errors."""
    rng, mean = np.random.default_rng(seed), np.array([3.0, -1.0, 0.5])
    factors = [mean]
    for _ in range(months - 1):
        factors.append(mean + 0.95 * (factors[-1] - mean) + rng.normal(0, [0.15, 0.2, 0.3]))
    errors = 0.03 * rng.standard_normal((months, MATURITIES.size))
    dates = pd.date_range("2000-01-31", periods=months, freq="ME")
    yields = np.array(factors) @ ns_loadings(MATURITIES).T + errors
    return pd.DataFrame(yields, index=dates, columns=MATURITIES)


def assert_blind_to_the_future(forecast, yields: pd.DataFrame, date: str) -> None:
    """The forecasts made before a date do not change with the yields from that date on.

    `forecast` returns errors by horizon and model; a forecast is the actual yield less its error.
    """
    other = yields.copy()
    other.loc[date:] += 1.5
    position = yields.index.get_loc(date)
    for h, models in forecast(yields).items():
        for name, errors in models.items():
            before = yields.index.get_indexer(errors.index) - h < position  # months of the origins
            first = (yields.loc[errors.index] - errors)[before]
            second = (other.loc[errors.index] - forecast(other)[h][name])[before]
            assert first.index[-1] >= pd.Timestamp(date)  # the last targets come after the date
            pd.testing.assert_frame_equal(first, second)


def test_two_step_forecasts_use_only_past_data():
    def forecast(yields):
        return forecasting.recursive_forecasts(yields, "2006-01-31", horizons=(1, 6))

    assert_blind_to_the_future(forecast, simulated_yields(100, seed=5), "2007-01-31")


def test_state_space_forecasts_use_only_past_data():
    def forecast(yields):
        out = forecasting.recursive_kalman_forecasts(yields, "2005-01-31", (1, 3), refit_every=24)
        fits = out.pop("fits")
        assert fits["converged"].all() and list(fits.index.year) == [2005, 2007]
        return {h: {"DNS": errors} for h, errors in out.items()}

    # The second estimation is on January 2007, the month before the change.
    assert_blind_to_the_future(forecast, simulated_yields(92, seed=8), "2007-02-28")


def test_diebold_mariano_statistic_matches_the_formula():
    rng = np.random.default_rng(6)
    e1, e2 = rng.standard_normal(200), 1.3 * rng.standard_normal(200)
    d = e1**2 - e2**2
    n = d.size
    # At a horizon of one month the autocovariances do not count.
    manual = math.sqrt((n - 1) / n) * d.mean() / math.sqrt(d.var() / n)
    res = forecasting.diebold_mariano(e1, e2, horizon=1)
    assert res["statistic"] == pytest.approx(manual, rel=1e-12)
    assert res["statistic"] < 0
    assert res["p_value"] == pytest.approx(2 * stats.t.sf(-manual, n - 1), rel=1e-12)
    assert math.isnan(forecasting.diebold_mariano(e1, e1)["statistic"])


def test_diebold_mariano_at_a_horizon_of_three_months():
    d = np.array([1.0, 2.0, -1.0, 0.5, 3.0, -2.0, 1.5, 0.0, 2.5, 1.0])
    n, c = d.size, d - d.mean()
    variance = (c @ c + 2 * (c[1:] @ c[:-1] + c[2:] @ c[:-2])) / n**2
    small_sample = math.sqrt((n + 1 - 6 + 6 / n) / n)
    res = forecasting.diebold_mariano(d + 10, np.full(n, 10.0), horizon=3, power=1)
    assert res["mean_loss_difference"] == pytest.approx(d.mean())
    assert res["statistic"] == pytest.approx(small_sample * d.mean() / math.sqrt(variance))


def test_forecasts_of_curves_that_follow_a_line_are_exact():
    # Every factor grows by the same amount each month: both regressions of the factors are exact.
    dates = pd.date_range("2000-01-31", periods=80, freq="ME")
    factors = np.array([3.0, -1.0, 0.5]) + np.outer(np.arange(80), [0.01, 0.02, -0.01])
    yields = pd.DataFrame(factors @ ns_loadings(MATURITIES).T, index=dates, columns=MATURITIES)
    errors = forecasting.recursive_forecasts(yields, "2005-01-31", horizons=(3,))[3]
    assert errors["random walk"].index[0] == dates[63] and len(errors["random walk"]) == 80 - 63
    np.testing.assert_allclose(errors["random walk"], yields.diff(3).iloc[63:], atol=1e-12)
    for model in ("DNS AR(1), direct", "DNS VAR(1)"):
        np.testing.assert_allclose(errors[model], 0.0, atol=1e-9)


def test_models_side_by_side():
    yields = simulated_yields(80, seed=3)
    errors, fits = forecasting.compare_models(yields, "2005-06-30", (1, 3), common_h=True)
    models = ["random walk", "DNS AR(1), direct", "DNS VAR(1)", "DNS state space"]
    assert [list(models_of) for models_of in errors.values()] == [models, models]
    alone = forecasting.recursive_kalman_forecasts(yields, "2005-06-30", (1, 3), common_h=True)
    pd.testing.assert_frame_equal(errors[3]["DNS state space"], alone[3])
    pd.testing.assert_frame_equal(fits, alone["fits"])


def test_table_of_the_diebold_mariano_statistics():
    rng = np.random.default_rng(0)
    unchanged, other = (pd.DataFrame(rng.normal(size=(100, 60))) for _ in range(2))
    errors = {2: {"random walk": unchanged, "other": 0.8 * other}}
    table = forecasting.diebold_mariano_table(errors, unchanged.columns)
    assert list(table.index) == [(2, "other")] and list(table) == list(unchanged)
    stars = []
    for column, text in table.loc[(2, "other")].items():
        test = forecasting.diebold_mariano(0.8 * other[column], unchanged[column], horizon=2)
        stars.append("*" * int(test["p_value"] < 0.05) + "*" * int(test["p_value"] < 0.01))
        assert text == f"{test['statistic']:+.2f}{stars[-1]}"
    assert set(stars) == {"", "*", "**"}


def test_relative_errors_by_period_and_model():
    dates = pd.date_range("2020-01-31", periods=4, freq="ME")
    unchanged = pd.DataFrame({1.0: [1.0, -1.0, 2.0, 2.0], 5.0: [2.0, 2.0, 1.0, 1.0]}, index=dates)
    errors = {6: {"random walk": unchanged, "half": unchanged / 2, "double": -2 * unchanged}}
    periods = {"first": ("2020-01-01", "2020-02-29"), "second": ("2020-03-01", "2020-04-30")}
    table = forecasting.relative_rmse(errors, periods)
    assert list(table.index.unique("model")) == ["half", "double"] and len(table) == 4
    np.testing.assert_allclose(table.xs("half", level="model"), 0.5)
    np.testing.assert_allclose(table.loc[("second", 6, "double")], [2.0, 2.0])
    assert forecasting.rmse(unchanged).to_dict() == pytest.approx({1.0: 2.5**0.5, 5.0: 2.5**0.5})
