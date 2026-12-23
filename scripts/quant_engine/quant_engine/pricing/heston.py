"""Heston model: interface to the C++ engine, reference implementations and calibration.

Model (risk-neutral measure):

    dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW^S_t
    dv_t = kappa (theta - v_t) dt + sigma sqrt(v_t) dW^v_t,   corr(dW^S, dW^v) = rho

Rates r and q are continuously compounded, maturities are in years.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
import pandas as pd
from scipy import integrate, optimize

from .. import require_cpp
from .black_scholes import bs_greeks, bs_price


@dataclass(frozen=True)
class HestonParams:
    """Parameters of the model; variances and rates of mean reversion are annual."""

    v0: float
    kappa: float
    theta: float
    sigma: float
    rho: float

    @property
    def feller_ratio(self) -> float:
        """2 kappa theta / sigma^2; the variance stays strictly positive if > 1."""
        return 2.0 * self.kappa * self.theta / self.sigma**2

    def as_tuple(self) -> tuple:
        """(v0, kappa, theta, sigma, rho), the order of the C++ engine."""
        return astuple(self)


# Fang and Oosterlee (2008), Table 4: S0 = K = 100, T = 1, r = q = 0.
FANG_OOSTERLEE_PARAMS = HestonParams(
    v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711
)
FANG_OOSTERLEE_REFERENCE_CALL = 5.785155450

# --------------------------------------------------------------------------- C++ engine


def _as_arrays(strikes, maturities, rates):
    strikes = np.atleast_1d(np.asarray(strikes, dtype=float))
    maturities = np.broadcast_to(np.asarray(maturities, dtype=float), strikes.shape).copy()
    rates = np.broadcast_to(np.asarray(rates, dtype=float), strikes.shape).copy()
    return strikes, maturities, rates


def price(S, strikes, maturities, rates, q, params: HestonParams, option_type="call"):
    """Fourier prices, vectorised over strikes, maturities and rates."""
    K, T, r = _as_arrays(strikes, maturities, rates)
    return require_cpp().heston_price(S, K, T, r, q, *params.as_tuple(), option_type)


def price_gradient(S, strikes, maturities, rates, q, params: HestonParams, option_type="call"):
    """Prices and, in closed form, their derivatives with respect to the parameters.

    The derivatives have one row for each option and the columns v0, kappa, theta, sigma and rho.
    """
    K, T, r = _as_arrays(strikes, maturities, rates)
    return require_cpp().heston_price_gradient(S, K, T, r, q, *params.as_tuple(), option_type)


def mc_price(
    S, strikes, T, r, q, params: HestonParams, n_steps=100, n_paths=200_000, seed=12345, n_threads=0
):
    """Monte Carlo prices with the QE scheme and their standard errors, in a dictionary."""
    K = np.atleast_1d(np.asarray(strikes, dtype=float))
    model, run = params.as_tuple(), (n_steps, n_paths, seed, n_threads)
    return require_cpp().heston_mc(S, K, T, r, q, *model, *run)


def implied_vols(prices, S, strikes, maturities, rates, q, option_type="call"):
    """Black-Scholes implied volatilities of option prices."""
    K, T, r = _as_arrays(strikes, maturities, rates)
    prices = np.asarray(prices, dtype=float)
    return require_cpp().bs_implied_vol(prices, S, K, T, r, q, option_type)


def model_vols(S, strikes, maturities, rates, q, params: HestonParams, option_type="call"):
    """Black-Scholes implied volatilities of the prices of the model."""
    options = (S, strikes, maturities, rates, q)
    return implied_vols(price(*options, params, option_type), *options, option_type)


def smile(S, years, rate, params: HestonParams, moneyness) -> pd.Series:
    """Implied volatility, %, by log-moneyness ln(K / F), of options with the same maturity."""
    strikes = S * np.exp(rate * years + np.asarray(moneyness, dtype=float))
    volatility = model_vols(S, strikes, years, rate, 0.0, params)
    return pd.Series(100 * volatility, index=moneyness)


# --------------------------------------------------------------------------- references


def cf_reference(u, T, r, q, params: HestonParams):
    """Characteristic function of ln(S_T/S_0) ("little Heston trap" form), NumPy."""
    v0, kappa, theta, sigma, rho = params.as_tuple()
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    a = kappa - rho * sigma * iu
    d = np.sqrt(a * a + sigma**2 * (iu + u * u))
    g = (a - d) / (a + d)
    e = np.exp(-d * T)
    C = (r - q) * iu * T + kappa * theta / sigma**2 * (
        (a - d) * T - 2.0 * np.log((1.0 - g * e) / (1.0 - g))
    )
    D = (a - d) / sigma**2 * (1.0 - e) / (1.0 - g * e)
    return np.exp(C + D * v0)


def call_price_reference(S, K, T, r, q, params: HestonParams):
    """Call price by adaptive quadrature of the Fourier representation used in C++.

    It is slow but independent of the C++ engine.
    """
    k = np.log(S / K)

    def integrand(u):
        shifted, plain = (cf_reference(v, T, r, q, params) for v in (u - 1j, u))
        return (np.exp(1j * u * k) * (S * shifted - K * plain) / (1j * u)).real

    total, lower, width, piece = 0.0, 0.0, 5.0, np.inf
    while abs(piece) >= 1e-15 * max(S, K) and lower <= 1e5:
        precision = {"epsabs": 1e-15, "epsrel": 1e-13, "limit": 200}
        piece, _ = integrate.quad(integrand, lower, lower + width, **precision)
        total += piece
        lower += width
    discount = np.exp(-r * T)
    return 0.5 * (S * np.exp(-q * T) - K * discount) + discount / np.pi * total


def mc_price_numpy(
    S, strikes, T, r, q, params: HestonParams, n_steps=100, n_paths=100_000, seed=12345
):
    """The QE scheme of `mc_price` in vectorised NumPy, a reference and a benchmark of the speed.

    Its random numbers differ from those of the C++ engine: the two agree within Monte Carlo error.
    """
    v0, kappa, theta, sigma, rho = params.as_tuple()
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    E = np.exp(-kappa * dt)
    K0 = -rho * kappa * theta * dt / sigma
    K1 = 0.5 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    K2 = 0.5 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    K3 = 0.5 * dt * (1.0 - rho**2)
    ln_s = np.full(n_paths, np.log(S))
    v = np.full(n_paths, v0)
    for _ in range(n_steps):
        m = theta + (v - theta) * E
        s2 = v * sigma**2 * E * (1.0 - E) / kappa + theta * sigma**2 * (1.0 - E) ** 2 / (
            2.0 * kappa
        )
        psi = s2 / m**2
        quad = psi <= 1.5
        v_next = np.empty_like(v)
        inv = 2.0 / psi[quad]
        b2 = inv - 1.0 + np.sqrt(inv) * np.sqrt(inv - 1.0)
        a = m[quad] / (1.0 + b2)
        v_next[quad] = a * (np.sqrt(b2) + rng.standard_normal(quad.sum())) ** 2
        exp_branch = ~quad
        p = (psi[exp_branch] - 1.0) / (psi[exp_branch] + 1.0)
        beta = (1.0 - p) / m[exp_branch]
        u = rng.random(exp_branch.sum())
        v_next[exp_branch] = np.where(
            u <= p, 0.0, np.log((1.0 - p) / np.maximum(1.0 - u, 1e-300)) / beta
        )
        noise = np.sqrt(np.maximum(K3 * v + K3 * v_next, 0.0)) * rng.standard_normal(n_paths)
        ln_s += (r - q) * dt + K0 + K1 * v + K2 * v_next + noise
        v = v_next
    ST = np.exp(ln_s)
    K = np.atleast_1d(np.asarray(strikes, dtype=float))
    payoff = np.maximum(ST[:, None] - K[None, :], 0.0)
    disc = np.exp(-r * T)
    return {
        "call": disc * payoff.mean(axis=0),
        "call_se": disc * payoff.std(axis=0, ddof=1) / np.sqrt(n_paths),
    }


# --------------------------------------------------------------------------- calibration


LOWER, UPPER = (1e-4, 1e-2, 1e-4, 1e-2, -0.999), (1.0, 20.0, 1.0, 3.0, 0.999)  # of the parameters


@dataclass
class CalibrationResult:
    """Calibrated parameters, errors in implied volatility (decimals) and report of the solver."""

    params: HestonParams
    rmse_vol: float
    max_abs_vol_error: float
    n_evaluations: int
    success: bool
    message: str


def calibrate(
    S, strikes, maturities, rates, q, market_vols, initial: HestonParams, option_type="call"
) -> CalibrationResult:
    """Calibrate Heston parameters to implied volatilities.

    The objective is the vector of price errors divided by the Black-Scholes
    vega at the market volatility, a first-order approximation of implied
    volatility errors that avoids inverting prices at every iteration. The
    trust-region least-squares solver receives the closed-form Jacobian of the
    prices (Cui, del Baño Rollin and Germano, 2017). The fit is reported in
    true implied-volatility terms.
    """
    options = (S, *_as_arrays(strikes, maturities, rates), q)
    market_vols = np.asarray(market_vols, dtype=float)
    market_prices = bs_price(*options, market_vols, option_type)
    vega = np.maximum(bs_greeks(*options, market_vols, option_type)["vega"], 1e-8)
    latest = {}  # SciPy asks for the residuals and then for the Jacobian at the same point

    def residuals(x):
        latest["x"] = x.copy()
        prices, latest["jacobian"] = price_gradient(*options, HestonParams(*x), option_type)
        return (prices - market_prices) / vega

    def jacobian(x):
        if not np.array_equal(latest.get("x"), x):
            residuals(x)
        return latest["jacobian"] / vega[:, None]

    tolerances = {"ftol": 1e-12, "xtol": 1e-12, "gtol": 1e-12, "max_nfev": 2000}
    start, bounds = np.array(initial.as_tuple()), (LOWER, UPPER)
    fit = optimize.least_squares(residuals, start, jacobian, bounds, x_scale="jac", **tolerances)
    params = HestonParams(*(float(v) for v in fit.x))
    errors = model_vols(*options, params, option_type) - market_vols
    rmse, largest = float(np.sqrt(np.mean(errors**2))), float(np.max(np.abs(errors)))
    return CalibrationResult(
        params, rmse, largest, int(fit.nfev), bool(fit.success), str(fit.message)
    )
