"""Nelson-Siegel model: limiting cases, exact likelihood and score, recovery of the parameters."""

import math
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from quant_engine.rates import nelson_siegel

MATURITIES = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])


def test_nelson_siegel_loadings_limits_and_curvature_peak():
    L = nelson_siegel.ns_loadings([1e-8, 1e4], nelson_siegel.DIEBOLD_LI_LAMBDA)
    np.testing.assert_allclose(L[0], [1.0, 1.0, 0.0], atol=1e-7)
    np.testing.assert_allclose(L[1], [1.0, 0.0, 0.0], atol=1e-3)
    # Short end to second order, (1 - e^{-x}) / x = 1 - x/2 + O(x^2): expm1 avoids the cancellation
    # of 1 - e^{-x}, which would leave an error of about eps / x = 3e-9 at x = 6e-8.
    x = nelson_siegel.DIEBOLD_LI_LAMBDA * 1e-8
    np.testing.assert_allclose(L[0], [1.0, 1.0 - x / 2, x / 2], rtol=0, atol=1e-15)
    grid = np.linspace(0.1, 10, 100_000)
    peak = grid[np.argmax(nelson_siegel.ns_loadings(grid)[:, 2])]
    assert peak * 12 == pytest.approx(29.4, abs=0.1)  # about 30 months (Diebold and Li, 2006)


def test_cross_sectional_fit_recovers_exact_factors():
    rng = np.random.default_rng(1)
    beta = rng.normal([4, -2, 1], 1.0, size=(50, 3))
    Y = pd.DataFrame(beta @ nelson_siegel.ns_loadings(MATURITIES).T, columns=MATURITIES)
    np.testing.assert_allclose(nelson_siegel.fit_ns_cross_section(Y).to_numpy(), beta, atol=1e-10)


def test_var_returns_the_coefficients_of_a_known_process():
    constant, A = np.array([0.3, -0.1]), np.array([[0.9, 0.05], [-0.1, 0.7]])
    path = [np.array([1.0, 2.0])]
    for _ in range(30):
        path.append(constant + A @ path[-1])
    var = nelson_siegel.fit_var1(path)
    np.testing.assert_allclose(var["c"], constant, atol=1e-10)
    np.testing.assert_allclose(var["A"], A, atol=1e-10)
    np.testing.assert_allclose(var["mean"], np.linalg.solve(np.eye(2) - A, constant))
    noisy = np.array(path) + np.random.default_rng(2).normal(0, 0.1, (31, 2))
    var = nelson_siegel.fit_var1(noisy)
    residuals = noisy[1:] - var["c"] - noisy[:-1] @ var["A"].T
    np.testing.assert_allclose(var["Sigma"], residuals.T @ residuals / (30 - 3))


def _small_model():
    A = np.array([[0.95, 0.02, 0.0], [0.0, 0.9, 0.05], [0.0, 0.0, 0.8]])
    Q = np.array([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.16]])
    return nelson_siegel.DNSModel(
        0.6,
        np.array([3.0, -1.0, 0.5]),
        A,
        Q,
        np.array([0.05, 0.03, 0.04]),
        np.array([1.0, 5.0, 10.0]),
    )


def test_kalman_loglikelihood_equals_the_joint_gaussian_density():
    model = _small_model()
    T = 6
    rng = np.random.default_rng(3)
    Y = rng.normal(2.0, 1.0, size=(T, 3))
    L = nelson_siegel.ns_loadings(model.maturities, model.lam)
    P = np.linalg.solve(np.eye(9) - np.kron(model.A, model.A), model.Q.ravel()).reshape(3, 3)
    cov_f = np.zeros((3 * T, 3 * T))
    for s in range(T):
        for t in range(T):
            block = (
                np.linalg.matrix_power(model.A, t - s) @ P
                if t >= s
                else P @ np.linalg.matrix_power(model.A, s - t).T
            )
            cov_f[3 * t : 3 * t + 3, 3 * s : 3 * s + 3] = block
    big_L = np.kron(np.eye(T), L)
    cov_y = big_L @ cov_f @ big_L.T + np.kron(np.eye(T), np.diag(model.h**2))
    mean_y = np.tile(L @ model.mu, T)
    exact = stats.multivariate_normal(mean_y, cov_y).logpdf(Y.ravel())
    assert nelson_siegel.kalman_filter_reference(model, Y)["loglik"] == pytest.approx(
        exact, rel=1e-10
    )
    assert nelson_siegel.kalman_filter(model, Y)["loglik"] == pytest.approx(exact, rel=1e-10)


def test_cpp_kalman_filter_matches_numpy_with_missing_values():
    model = _small_model()
    rng = np.random.default_rng(7)
    Y = rng.normal(2.0, 1.0, size=(40, 3))
    Y[5, 1] = np.nan
    Y[12, :] = np.nan
    ref = nelson_siegel.kalman_filter_reference(model, Y)
    fast = nelson_siegel.kalman_filter(model, Y)
    assert fast["loglik"] == pytest.approx(ref["loglik"], rel=1e-11)
    np.testing.assert_allclose(fast["filtered"], ref["filtered"], atol=1e-10)
    np.testing.assert_allclose(fast["predicted"], ref["predicted"], atol=1e-10)
    np.testing.assert_allclose(fast["filtered"][12], fast["predicted"][12])  # no data, no update


def test_parameter_packing_round_trip():
    model = _small_model()
    back = nelson_siegel.DNSModel.unpack(model.pack(), model.maturities)
    for name in ("mu", "A", "Q", "h"):
        np.testing.assert_allclose(getattr(back, name), getattr(model, name), rtol=1e-12)
    assert back.lam == pytest.approx(model.lam)
    model.h = np.full(3, 0.04)
    model.common_h = True
    theta = model.pack()
    assert theta.size == 20
    back = nelson_siegel.DNSModel.unpack(theta, model.maturities)
    assert back.common_h and np.allclose(back.h, 0.04)
    assert len(nelson_siegel.parameter_names(model.maturities, True)) == 20


@pytest.mark.parametrize("common_h", [False, True])
def test_score_matches_the_reference_likelihood(common_h):
    model = _small_model()
    if common_h:
        model.h, model.common_h = np.full(3, 0.04), True
    Y = np.random.default_rng(9).normal(2.0, 1.0, size=(30, 3))
    Y[4, 0] = np.nan
    Y[11, :] = np.nan
    theta = model.pack()

    def loglik(x):
        return nelson_siegel.kalman_filter_reference(
            nelson_siegel.DNSModel.unpack(x, model.maturities), Y
        )["loglik"]

    value, gradient = nelson_siegel.loglik_gradient(model, Y)
    numeric = [(loglik(theta + e) - loglik(theta - e)) / 2e-5 for e in 1e-5 * np.eye(theta.size)]
    assert value == pytest.approx(loglik(theta), rel=1e-11)
    np.testing.assert_allclose(gradient, numeric, rtol=1e-5, atol=1e-4)


def test_maximum_likelihood_recovers_simulated_parameters():
    rng = np.random.default_rng(4)
    T, lam = 500, 0.7
    A = np.diag([0.98, 0.95, 0.9])
    mu = np.array([3.0, -1.5, 0.5])
    C = np.diag([0.15, 0.25, 0.4])
    L = nelson_siegel.ns_loadings(MATURITIES, lam)
    f = np.zeros((T, 3))
    f[0] = mu
    for t in range(1, T):
        f[t] = mu + A @ (f[t - 1] - mu) + C @ rng.standard_normal(3)
    Y = pd.DataFrame(f @ L.T + 0.03 * rng.standard_normal((T, MATURITIES.size)), columns=MATURITIES)
    model = nelson_siegel.fit_dns_kalman(Y, lam0=0.5)
    assert model.lam == pytest.approx(lam, rel=0.05)
    # Tolerances of the size of the sampling errors with 500 months.
    np.testing.assert_allclose(np.diag(model.A), np.diag(A), atol=0.05)
    np.testing.assert_allclose(model.h, 0.03, rtol=0.2)
    se = nelson_siegel.dns_standard_errors(model, Y)
    assert np.all(np.isfinite(se.to_numpy())) and np.all(se.to_numpy() > 0)
    assert abs(math.log(model.lam) - math.log(lam)) < 4 * se["log lambda"]
    for i, name in enumerate(nelson_siegel.FACTORS):
        assert abs(model.A[i, i] - A[i, i]) < 4 * se[f"A {name}<-{name}"]
    assert model.converged
    # Convergence does not hinge on rounding: with data changed by 1e-12 of their value the fit
    # still converges, and the estimates move by less than 1e-4, a hundredth of their standard
    # errors.
    perturbed = nelson_siegel.fit_dns_kalman(Y * (1 + 1e-12), lam0=0.5)
    assert perturbed.converged
    np.testing.assert_allclose(perturbed.pack(), model.pack(), atol=1e-4)
    # The measurement errors of the simulated data are the same at every maturity.
    common = nelson_siegel.fit_dns_kalman(Y, lam0=0.5, common_h=True)
    assert common.converged and common.common_h
    assert common.h[0] == pytest.approx(0.03, rel=0.1)
    assert common.lam == pytest.approx(lam, rel=0.05)


def test_the_best_of_the_optima_is_kept(monkeypatch):
    model = _small_model()
    Y = np.random.default_rng(1).normal(2.0, 1.0, (40, 3))
    logliks = iter([5.0, 7.0, 9.0, 8.0])  # common variance first, then the three starting points

    def optimum(start, *options):
        return replace(start, loglik=next(logliks))

    monkeypatch.setattr(nelson_siegel, "_maximise_likelihood", optimum)
    fit = nelson_siegel.fit_dns_kalman(pd.DataFrame(Y, columns=model.maturities))
    assert fit.loglik == 9.0 and not fit.common_h


def test_forecast_returns_to_the_mean():
    model = _small_model()
    L = nelson_siegel.ns_loadings(model.maturities, model.lam)
    state = np.array([1.0, 0.5, 2.0])
    np.testing.assert_allclose(model.forecast(state, 0), L @ state)
    one = model.mu + model.A @ (state - model.mu)
    np.testing.assert_allclose(model.forecast(state, 1), L @ one)
    np.testing.assert_allclose(model.forecast(state, 2), model.forecast(one, 1))
    np.testing.assert_allclose(model.forecast(state, 1000), L @ model.mu, atol=1e-12)
