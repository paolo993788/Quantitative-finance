"""VaR and ES against known values and numerical integration, and statistics of the returns."""

import numpy as np
import pandas as pd
import pytest
from scipy import integrate, stats

from quant_engine.risk import measures


def test_currency_returns_of_a_euro_investor():
    dates = pd.bdate_range("2024-01-01", periods=3)
    rates = pd.DataFrame({"USD": [1.10, 1.00, 1.00], "JPY": [150.0, 150.0, 120.0]}, index=dates)
    returns = measures.currency_returns(rates)
    assert list(returns) == ["USD", "JPY", "portfolio"] and len(returns) == 2
    # A dollar rises from 1/1.10 to 1 euro: 10%. The portfolio earns half of it on the first day.
    np.testing.assert_allclose(returns["USD"], [100 * np.log(1.10), 0.0], atol=1e-12)
    np.testing.assert_allclose(returns["portfolio"], 100 * np.log([1.05, 1.125]))


def test_ljung_box_matches_its_formula_and_detects_autocorrelation():
    rng = np.random.default_rng(0)
    x = rng.standard_normal(500)
    q, p = measures.ljung_box(x, lags=2)
    c = x - x.mean()
    r1, r2 = (np.sum(c[k:] * c[:-k]) / np.sum(c * c) for k in (1, 2))
    assert q == pytest.approx(500 * 502 * (r1**2 / 499 + r2**2 / 498))
    assert p == pytest.approx(stats.chi2.sf(q, 2)) and p > 0.01
    assert measures.ljung_box(x[1:] + 0.5 * x[:-1])[1] < 1e-6
    assert measures.annual_volatility(0.25) == pytest.approx(0.5 * np.sqrt(252))
    table = measures.describe(pd.DataFrame({"a": x}))
    assert table.loc["a", "ann. volatility (%)"] == pytest.approx(x.std(ddof=1) * np.sqrt(252))
    assert table.loc["a", "Ljung-Box(20) r p"] == pytest.approx(measures.ljung_box(x)[1])


def test_normal_var_es_known_values():
    var, es = measures.normal_var_es(0.0, 1.0, 0.01)
    assert var == pytest.approx(2.326347874, abs=1e-9)
    _, es975 = measures.normal_var_es(0.0, 1.0, 0.025)
    assert es975 == pytest.approx(stats.norm.pdf(stats.norm.ppf(0.975)) / 0.025, rel=1e-12)
    assert es975 == pytest.approx(2.337802, abs=1e-6)


def test_student_t_es_by_integration():
    nu, alpha = 5.0, 0.025
    var, es = measures.student_t_var_es(0.0, 1.0, nu, alpha)
    scale = np.sqrt((nu - 2) / nu)
    tail, _ = integrate.quad(
        lambda x: -x * scale * stats.t.pdf(x, nu), -np.inf, stats.t.ppf(alpha, nu)
    )
    assert es == pytest.approx(tail / alpha, rel=1e-8)
    assert var == pytest.approx(-scale * stats.t.ppf(alpha, nu), rel=1e-12)


def test_student_t_tends_to_normal():
    var_t, es_t = measures.student_t_var_es(0.1, 2.0, 1e7, 0.01)
    var_n, es_n = measures.normal_var_es(0.1, 2.0, 0.01)
    assert var_t == pytest.approx(var_n, rel=1e-5)
    assert es_t == pytest.approx(es_n, rel=1e-5)


def test_historical_simulation_of_a_sample_and_of_a_window():
    sample = np.arange(1.0, 41.0) - 20.5
    var, es = measures.historical_var_es(sample, alpha=0.025)
    assert var == pytest.approx(-np.quantile(sample, 0.025))
    assert es == pytest.approx(19.5)  # only the smallest value is below the 2.5% quantile
    # With 41 values the 2.5% quantile is the second one, which belongs to the tail.
    assert measures.historical_var_es(np.arange(41.0), alpha=0.025) == (-1.0, -0.5)
    returns = pd.Series(np.arange(10.0) - 5.0)
    table = measures.rolling_var_es(returns, window=5, alpha=0.2)
    assert table.index[0] == 4  # the window includes the day of its label
    assert table["var"].iloc[0] == pytest.approx(-np.quantile(returns.iloc[:5], 0.2))
    two_days = measures.rolling_var_es(returns, window=5, alpha=0.2, horizon=2)
    sums = returns.iloc[1:6].to_numpy() + returns.iloc[:5].to_numpy()
    assert two_days.index[0] == 5
    assert two_days["var"].iloc[0] == pytest.approx(-np.quantile(sums, 0.2))


def test_forecasts_of_four_models_use_the_days_before():
    rng = np.random.default_rng(1)
    dates = pd.bdate_range("2020-01-01", periods=600)
    returns = pd.Series(rng.standard_normal(600), index=dates)
    returns.iloc[550] = -25.0  # a loss that the forecast of its day cannot know
    model = pd.DataFrame({"mu": 0.1, "sigma": 2.0, "nu": 5.0}, index=dates[550:])
    model["fhs_var_0.01"], model["fhs_es_0.01"] = 3.0, 4.0
    tables = measures.forecasts(returns, model, model, 0.01)
    assert list(tables["var"]) == list(measures.MODELS) and tables["es"].index.equals(model.index)
    day = dates[550]
    before = returns.iloc[50:550]  # 500 days, without the day of the forecast
    row = tables["var"].loc[day], tables["es"].loc[day]
    assert (row[0]["HS"], row[1]["HS"]) == pytest.approx(measures.historical_var_es(before, 0.01))
    normal = measures.normal_var_es(0.1, 2.0, 0.01)
    assert (row[0]["GARCH-N"], row[1]["GARCH-N"]) == pytest.approx(normal)
    student = measures.student_t_var_es(0.1, 2.0, 5.0, 0.01)
    assert (row[0]["GJR-t"], row[1]["GJR-t"]) == pytest.approx(student)
    assert (row[0]["FHS"], row[1]["FHS"]) == (3.0, 4.0)
