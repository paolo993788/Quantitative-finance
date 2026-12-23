"""GARCH engine: likelihood, estimation, parameter recovery and rolling forecasts."""

import numpy as np
import pandas as pd
import pytest

from quant_engine import require_cpp
from quant_engine.risk import garch

TRUE = {"mu": 0.02, "omega": 0.02, "alpha": 0.04, "gamma": 0.08, "beta": 0.90, "nu": 6.0}


@pytest.fixture(scope="module")
def simulated():
    return garch.simulate(TRUE, 20_000, seed=11)


@pytest.mark.parametrize(
    "model,dist", [("gjr", "t"), ("garch", "normal"), ("gjr", "normal"), ("garch", "t")]
)
def test_cpp_likelihood_matches_python(simulated, model, dist):
    r = simulated[:3000]
    assert garch.nll(r, TRUE, model, dist) == pytest.approx(
        garch.nll_reference(r, TRUE, model, dist), rel=1e-11
    )


@pytest.mark.parametrize("model,dist", [("gjr", "t"), ("garch", "normal")])
def test_estimates_match_scipy_reference(simulated, model, dist):
    r = simulated[:2000]
    cpp = garch.fit(r, model, dist, std_errors=False)
    ref = garch.fit_reference(r, model, dist)
    # Both reach the same maximum: log-likelihoods within 1e-4 (the
    # reference stops at ftol = 1e-12 on a 2000-term sum).
    assert cpp.loglik >= ref.loglik - 1e-4
    for name in ("mu", "omega", "alpha", "beta"):
        assert cpp.params[name] == pytest.approx(ref.params[name], rel=2e-2, abs=2e-3)


def test_gradient_matches_the_likelihood(simulated):
    r, x = simulated[:1500], np.array([0.03, 0.03, 0.05, 0.06, 0.87, 7.0])

    def nll(v):
        return garch.nll_reference(r, dict(zip(garch.PARAM_NAMES, v)))

    value, gradient = require_cpp().garch_nll_gradient(r, *x)
    # Central differences with step 1e-5: truncation and rounding stay below 1e-5 of the gradient.
    numeric = [(nll(x + e) - nll(x - e)) / 2e-5 for e in 1e-5 * np.eye(6)]
    assert value == pytest.approx(nll(x), rel=1e-12)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-3)


def test_quasi_newton_is_never_worse_than_nelder_mead(simulated):
    for start in range(0, 6000, 1000):
        r = simulated[start : start + 1000]
        bfgs, simplex = (
            garch.fit(r, std_errors=False, method=method) for method in ("bfgs", "nelder-mead")
        )
        assert bfgs.loglik >= simplex.loglik - 1e-6


def test_parameter_recovery(simulated):
    fit = garch.fit(simulated, "gjr", "t")
    for name, value in TRUE.items():
        # Within four asymptotic standard errors of the true value.
        assert abs(fit.params[name] - value) < 4 * fit.std_errors[name], name
    assert fit.persistence < 1


def test_rolling_forecast_uses_only_past_data(simulated):
    r = pd.Series(simulated[:1400], index=pd.bdate_range("2010-01-01", periods=1400))
    out = garch.rolling_forecast(r, window=1000, refit_every=100, alphas=(0.01,))
    # First forecast: parameters fitted on the first window, variance filtered to its end.
    first_fit = garch.fit(r.iloc[:1000], std_errors=False)
    s2 = garch.conditional_variance(r.iloc[:1000], first_fit.params)
    assert out["sigma"].iloc[0] == pytest.approx(np.sqrt(s2[-1]), rel=1e-10)
    # Changing a future return must not change earlier forecasts.
    shocked = r.copy()
    shocked.iloc[1300] += 25.0
    out2 = garch.rolling_forecast(shocked, window=1000, refit_every=100, alphas=(0.01,))
    pd.testing.assert_series_equal(out["sigma"].iloc[:301], out2["sigma"].iloc[:301])
    assert out["sigma"].iloc[301] != out2["sigma"].iloc[301]


def test_standard_errors_match_the_exact_gradient(simulated):
    r = simulated[:4000]
    fit = garch.fit(r)
    x = np.array([fit.params[name] for name in garch.PARAM_NAMES])
    steps = 1e-5 * np.maximum(np.abs(x), 0.01)

    def gradient(v):
        return np.array(require_cpp().garch_nll_gradient(r, *v)[1])

    shifts = zip(steps, np.diag(steps))
    hessian = [(gradient(x + e) - gradient(x - e)) / (2 * h) for h, e in shifts]
    expected = np.sqrt(np.diag(np.linalg.inv(hessian)))
    actual = [fit.std_errors[name] for name in garch.PARAM_NAMES]
    np.testing.assert_allclose(actual, expected, rtol=0.01)


def test_statistics_of_a_result():
    params = {"mu": 0.0, "omega": 0.02, "alpha": 0.05, "gamma": 0.10, "beta": 0.85, "nu": 6.0}
    result = garch.GarchResult("gjr", "t", params, {}, -1000.0, 500, True)
    assert result.persistence == pytest.approx(0.95)
    assert 0.95**result.half_life == pytest.approx(0.5)
    assert result.aic == 2000 + 2 * 6 and result.bic == pytest.approx(2000 + 6 * np.log(500))
    # The next variance follows the recursion of the engine, from the long-run level of today.
    for shock in (-2.0, 1.5):
        *_, today, following = garch.conditional_variance([0.5, shock], params)
        expected = following + 0.85 * (0.02 / 0.05 - today)
        assert garch.news_impact_curve(result, shock) == pytest.approx(expected)
