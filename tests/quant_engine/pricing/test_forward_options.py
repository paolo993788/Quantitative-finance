"""Prices of options on forward rates, against numerical integration and known limits."""

import math

import numpy as np
import pytest
from scipy.integrate import quad

from quant_engine.pricing.forward_options import bachelier_price, shifted_black76_price


def _expected_payoff(terminal, normal_boundary, strike, option_type):
    direction = 1 if option_type == "call" else -1

    def discounted_integrand(z):
        payoff = max(direction * (terminal(z) - strike), 0)
        return payoff * math.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)

    return quad(discounted_integrand, -12, 12, points=[normal_boundary], epsabs=1e-13)[0]


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_bachelier_matches_gaussian_payoff_integration(option_type):
    forward, strike, expiry, vol, pv = -0.0125, -0.008, 2.25, 0.006, 1.8
    stddev = vol * math.sqrt(expiry)
    payoff = _expected_payoff(
        lambda z: forward + stddev * z, (strike - forward) / stddev, strike, option_type
    )
    price = bachelier_price(forward, strike, expiry, vol, option_type, pv_factor=pv)
    assert np.isscalar(price)
    assert price == pytest.approx(pv * payoff, rel=1e-11)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_shifted_black_matches_lognormal_payoff_integration(option_type):
    forward, strike, expiry, vol, pv, shift = -0.006, 0.004, 3.5, 0.30, 2.8, 0.025
    stddev = vol * math.sqrt(expiry)
    log_boundary = (math.log((strike + shift) / (forward + shift)) + 0.5 * stddev**2) / stddev
    payoff = _expected_payoff(
        lambda z: (forward + shift) * math.exp(-0.5 * stddev**2 + stddev * z) - shift,
        log_boundary,
        strike,
        option_type,
    )
    price = shifted_black76_price(
        forward, strike, expiry, vol, option_type, shift=shift, pv_factor=pv
    )
    assert price == pytest.approx(pv * payoff, rel=1e-11)


@pytest.mark.parametrize(
    "pricer,extra",
    [
        (bachelier_price, {}),
        (shifted_black76_price, {"shift": np.array([[0.02], [0.03]])}),
    ],
)
def test_broadcast_payer_receiver_parity_and_deterministic_limit(pricer, extra):
    forward = np.array([[-0.01], [0.02]])
    strike = np.array([-0.01, 0.005, 0.03])
    expiry = np.array([[0.0], [2.0]])
    volatility = np.array([0, 0.005, 0.01])
    pv = np.array([0.95, 0.9, 0.0])
    call = pricer(forward, strike, expiry, volatility, pv_factor=pv, **extra)
    put = pricer(forward, strike, expiry, volatility, "put", pv_factor=pv, **extra)
    spread = forward - strike

    assert call.shape == (2, 3)
    np.testing.assert_allclose(call - put, pv * spread, atol=1e-15)
    np.testing.assert_array_equal(call[0], (pv * np.maximum(spread, 0))[0])
    np.testing.assert_array_equal(put[:, 0], (pv * np.maximum(-spread, 0))[:, 0])
    assert (call[:, -1] == 0).all() and (put[:, -1] == 0).all()


def test_shifted_black_matches_black_after_application_of_shift():
    np.testing.assert_allclose(
        shifted_black76_price(-0.014, [-0.016, -0.012, -0.002], 4.0, 0.35, shift=0.025),
        shifted_black76_price(0.011, [0.009, 0.013, 0.023], 4.0, 0.35),
        rtol=1e-13,
        atol=0.0,
    )


def test_black_atm_premium_retains_precision_at_small_volatility():
    rate, stddev = 0.02, 1e-17
    price = shifted_black76_price(rate, rate, 1.0, stddev)
    assert price == pytest.approx(rate * stddev / math.sqrt(2 * math.pi), rel=1e-15, abs=0.0)


@pytest.mark.parametrize(
    "pricer,vol,extra",
    [
        (bachelier_price, 0.005, {}),
        (shifted_black76_price, 0.27, {"shift": 0.025}),
    ],
)
def test_constant_volatility_prices_decrease_convexly_in_strike(pricer, vol, extra):
    strikes = np.linspace(-0.01, 0.04, 51)
    prices = pricer(0.006, strikes, 1.5, vol, **extra)
    assert np.all(np.diff(prices) < 0)
    assert np.all(np.diff(prices, n=2) >= -1e-15)


@pytest.mark.parametrize("pricer", [bachelier_price, shifted_black76_price])
@pytest.mark.parametrize(
    "override",
    [
        {"forward": np.nan},
        {"strike": np.inf},
        {"expiry": -1.0},
        {"volatility": -0.001},
        {"pv_factor": -1.0},
        {"option_type": "payer"},
    ],
)
def test_invalid_inputs_are_rejected(pricer, override):
    inputs = dict(forward=0.015, strike=0.02, expiry=1.0, volatility=0.02)
    inputs.update(override)
    with pytest.raises(ValueError):
        pricer(**inputs)


@pytest.mark.parametrize("shift", [0, -0.01, np.inf])
def test_log_normal_domain_requires_positive_finite_shifted_rates(shift):
    with pytest.raises(ValueError, match="shifted forward and strike"):
        shifted_black76_price(-0.01, 0.012, 1.0, 0.15, shift=shift)
