"""Shifted Black implied volatility from Hagan et al.'s SABR approximation.

Rates and shifts are decimals, expiry is in years and Black volatilities are
annualised decimals. The approximation describes one expiry at a time.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike
from scipy.optimize import least_squares


@dataclass(frozen=True)
class SabrParameters:
    """Initial volatility scale, CEV exponent, correlation and volatility of volatility."""

    alpha: float
    beta: float
    rho: float
    nu: float

    def __post_init__(self) -> None:
        if not isfinite(self.alpha) or self.alpha <= 0.0:
            raise ValueError("alpha must be finite and positive")
        if not 0.0 <= self.beta <= 1.0:
            raise ValueError("beta must be between zero and one")
        if not -1.0 < self.rho < 1.0:
            raise ValueError("rho must be strictly between minus one and one")
        if not isfinite(self.nu) or self.nu < 0.0:
            raise ValueError("nu must be finite and non-negative")


@dataclass(frozen=True)
class SabrCalibration:
    """Calibrated parameters, quote RMSE in decimal volatility and residual evaluations."""

    parameters: SabrParameters
    rmse: float
    nfev: int


def _smile_coordinates(forward, strike, expiry, beta, shift):
    if not isfinite(shift):
        raise ValueError("shift must be finite")
    f, k, t = np.broadcast_arrays(
        np.asarray(forward, dtype=float),
        np.asarray(strike, dtype=float),
        np.asarray(expiry, dtype=float),
    )
    with np.errstate(over="ignore", invalid="ignore"):
        f = f + shift
        k = k + shift
    if not np.all(np.isfinite(f) & (f > 0.0) & np.isfinite(k) & (k > 0.0)):
        raise ValueError("shifted forwards and strikes must be finite and positive")
    if not np.all(np.isfinite(t) & (t >= 0.0)):
        raise ValueError("expiry must be finite and non-negative")
    log_f, log_k = np.log(f), np.log(k)
    log_moneyness = log_f - log_k
    geometric_power = np.exp(0.5 * (1.0 - beta) * (log_f + log_k))
    return log_moneyness, geometric_power, t


def _hagan_volatility(log_moneyness, geometric_power, expiry, alpha, beta, rho, nu):
    exponent = 1.0 - beta
    scaled_alpha = alpha / geometric_power
    z = (nu / scaled_alpha) * log_moneyness

    # x(z) is zero at the money. Its ratio with z has a smooth Taylor limit.
    small = np.abs(z) < 1e-4
    ratio = np.empty_like(z)
    local = z[small]
    ratio[small] = 1.0 - rho * local / 2.0 + (2.0 - 3.0 * rho**2) * local**2 / 12.0
    outer = z[~small]
    denominator = np.sqrt((1.0 - rho) * (1.0 + rho))
    x = np.arcsinh((outer - rho) / denominator) + np.arctanh(rho)
    ratio[~small] = outer / x

    log_term_squared = (exponent * log_moneyness) ** 2
    moneyness_adjustment = 1.0 + log_term_squared / 24.0 + log_term_squared**2 / 1920.0
    time_adjustment = (
        (exponent * scaled_alpha) ** 2 / 24.0
        + rho * beta * nu * scaled_alpha / 4.0
        + (2.0 - 3.0 * rho**2) * nu**2 / 24.0
    )
    return scaled_alpha * ratio / moneyness_adjustment * (1.0 + expiry * time_adjustment)


def sabr_implied_volatility(
    forward: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    parameters: SabrParameters,
    *,
    shift: float = 0.0,
) -> np.ndarray | np.float64:
    """Evaluate a shifted Black smile with NumPy broadcasting.

    Both the forward and the strike must be strictly positive after applying
    the shift. A non-positive result means the asymptotic approximation has
    left its usable range.
    """
    p = parameters
    coordinates = _smile_coordinates(forward, strike, expiry, p.beta, shift)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        volatility = _hagan_volatility(*coordinates, p.alpha, p.beta, p.rho, p.nu)
    if not np.all(np.isfinite(volatility) & (volatility > 0.0)):
        raise ValueError("SABR approximation produced a non-finite or non-positive volatility")
    return volatility


def fit_sabr(
    forward: float,
    strikes: ArrayLike,
    expiry: float,
    implied_volatilities: ArrayLike,
    *,
    beta: float,
    shift: float = 0.0,
) -> SabrCalibration:
    """Fit alpha, rho and nu to one expiry by unweighted least squares.

    Fix beta and shift externally. Provide at least four distinct strikes
    and positive shifted Black volatility quotes in decimal units.
    """
    strikes = np.asarray(strikes, dtype=float)
    quotes = np.asarray(implied_volatilities, dtype=float)
    if strikes.ndim != 1 or quotes.shape != strikes.shape or np.unique(strikes).size < 4:
        raise ValueError("provide matching one-dimensional quotes at four or more distinct strikes")
    if not np.all(np.isfinite(quotes) & (quotes > 0.0)):
        raise ValueError("implied volatilities must be finite and positive")
    if not isfinite(expiry) or expiry <= 0.0:
        raise ValueError("calibration expiry must be finite and positive")
    if not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be between zero and one")
    coordinates = _smile_coordinates(forward, strikes, expiry, beta, shift)
    nearest = np.argmin(np.abs(strikes - forward))
    alpha_start = quotes[nearest] * (forward + shift) ** (1.0 - beta)

    def residuals(trial):
        alpha, rho, nu = trial
        return _hagan_volatility(*coordinates, alpha, beta, rho, nu) - quotes

    rho_limit = np.nextafter(1.0, 0.0)
    result = least_squares(
        residuals,
        (alpha_start, 0.0, 0.3),
        bounds=((np.finfo(float).tiny, -rho_limit, 0.0), (np.inf, rho_limit, np.inf)),
        x_scale="jac",
        ftol=1e-12,
        xtol=1e-12,
        gtol=1e-12,
    )
    if not result.success:
        raise RuntimeError(f"SABR calibration did not converge: {result.message}")
    alpha, rho, nu = map(float, result.x)
    parameters = SabrParameters(alpha, beta, rho, nu)
    errors = sabr_implied_volatility(forward, strikes, expiry, parameters, shift=shift) - quotes
    return SabrCalibration(parameters, float(np.sqrt(np.mean(errors**2))), result.nfev)
