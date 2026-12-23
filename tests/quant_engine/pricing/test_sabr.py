"""SABR smile against published values, its limits and its calibration."""

import numpy as np
import pytest

from quant_engine.pricing.forward_options import shifted_black76_price
from quant_engine.pricing.sabr import SabrParameters, fit_sabr, sabr_implied_volatility


def test_hagan_matches_published_quantlib_values_with_and_without_shift():
    # QuantLib test-suite/interpolations.cpp, testSabrInterpolation.
    p = SabrParameters(alpha=0.3, beta=0.6, rho=0.01, nu=0.02)
    strikes = np.array([0.03, 0.038, 0.04, 0.05, 0.06, 0.09])
    reference = np.array([
        1.16725837321531,
        1.11299079244474,
        1.10145609357162,
        1.05226642581503,
        1.01326171139321,
        0.930289384251337,
    ])
    np.testing.assert_allclose(
        sabr_implied_volatility(0.039, strikes, 1.0, p), reference, rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        sabr_implied_volatility(0.039 - 0.05, strikes - 0.05, 1.0, p, shift=0.05),
        reference,
        rtol=0,
        atol=1e-12,
    )


def test_atm_limit_and_near_atm_are_stable():
    p = SabrParameters(alpha=0.028, beta=0.5, rho=-0.61, nu=0.47)
    forward, expiry = 0.024, 7.0
    c = p.alpha * forward ** (p.beta - 1)
    atm = c * (
        1
        + expiry
        * (
            ((1 - p.beta) * c) ** 2 / 24
            + p.rho * p.beta * p.nu * c / 4
            + (2 - 3 * p.rho**2) * p.nu**2 / 24
        )
    )
    strikes = forward * (1 + np.array([-1e-10, 0, 1e-10]))
    np.testing.assert_allclose(
        sabr_implied_volatility(forward, strikes, expiry, p), atm, rtol=2e-10, atol=0
    )
    assert sabr_implied_volatility(forward, forward, expiry, p) == pytest.approx(atm, rel=1e-14)


def test_expansion_near_the_money_continues_the_exact_formula():
    # With beta = 1 and no time to expiry the volatility is alpha z / x(z), z = nu / alpha ln(F /
    # K).
    p = SabrParameters(alpha=0.2, beta=1.0, rho=-0.7, nu=0.4)
    z = np.array([-9e-5, -3e-5, 5e-5, 9.9e-5])  # the expansion is used below 1e-4
    change = z**2 - 2 * p.rho * z
    x = np.log1p((change / (1 + np.sqrt(1 + change)) + z) / (1 - p.rho))
    volatility = sabr_implied_volatility(0.03, 0.03 * np.exp(-z / 2), 0.0, p)
    np.testing.assert_allclose(volatility, p.alpha * z / x, rtol=1e-11)


def test_zero_volvol_and_unit_beta_give_a_flat_black_smile():
    p = SabrParameters(alpha=0.23, beta=1.0, rho=0.8, nu=0.0)
    strikes = np.array([0.01, 0.04, 0.1])
    expiries = np.array([[0.0], [0.5], [10.0]])
    np.testing.assert_allclose(
        sabr_implied_volatility(0.03, strikes, expiries, p), np.full((3, 3), 0.23)
    )


def test_calibration_recovers_a_synthetic_negative_rate_smile():
    p = SabrParameters(alpha=0.034, beta=0.5, rho=-0.32, nu=0.65)
    forward, expiry, shift = -0.004, 3.0, 0.025
    strikes = forward + np.linspace(-0.012, 0.018, 13)
    quotes = sabr_implied_volatility(forward, strikes, expiry, p, shift=shift)
    result = fit_sabr(forward, strikes, expiry, quotes, beta=p.beta, shift=shift)
    np.testing.assert_allclose(
        [result.parameters.alpha, result.parameters.rho, result.parameters.nu],
        [p.alpha, p.rho, p.nu],
        atol=1e-8,
    )
    assert result.rmse < 1e-10


def test_calibrated_smile_prices_synthetic_payer_and_receiver_quotes():
    forward, expiry, shift = -0.004, 3.0, 0.025
    strikes = np.linspace(-0.016, 0.014, 13)
    parameters = SabrParameters(alpha=0.034, beta=0.5, rho=-0.32, nu=0.65)
    quotes = sabr_implied_volatility(forward, strikes, expiry, parameters, shift=shift)
    fit = fit_sabr(forward, strikes, expiry, quotes, beta=parameters.beta, shift=shift)
    fitted_volatility = sabr_implied_volatility(
        forward, strikes, expiry, fit.parameters, shift=shift
    )
    payer = shifted_black76_price(
        forward, strikes, expiry, fitted_volatility, shift=shift, pv_factor=4.7
    )
    receiver = shifted_black76_price(
        forward, strikes, expiry, fitted_volatility, "put", shift=shift, pv_factor=4.7
    )
    np.testing.assert_allclose(payer - receiver, 4.7 * (forward - strikes), rtol=0, atol=1e-12)
    assert np.all(np.diff(payer) < 0)
    assert np.all(np.diff(payer, n=2) > 0)


@pytest.mark.parametrize(
    ("alpha", "beta", "rho", "nu"),
    [(0.0, 0.5, 0.0, 0.5), (0.03, 1.1, 0.0, 0.5), (0.03, 0.5, 1.0, 0.5), (0.03, 0.5, 0.0, -0.5)],
)
def test_parameters_reject_invalid_domains(alpha, beta, rho, nu):
    with pytest.raises(ValueError):
        SabrParameters(alpha=alpha, beta=beta, rho=rho, nu=nu)


def test_quotes_and_market_inputs_must_be_valid():
    p = SabrParameters(alpha=0.034, beta=0.5, rho=-0.32, nu=0.65)
    with pytest.raises(ValueError, match="shifted forwards and strikes"):
        sabr_implied_volatility(-0.01, [0.02, 0.03], 1.0, p)
    with pytest.raises(ValueError, match="expiry"):
        sabr_implied_volatility(0.01, 0.02, np.nan, p)
    with pytest.raises(ValueError, match="four or more distinct"):
        fit_sabr(0.02, [0.01, 0.02, 0.03, 0.03], 1.0, [0.3] * 4, beta=p.beta)
