"""Analytic European option prices under normal and shifted lognormal dynamics.

Rates and volatilities use decimal units. Normal volatility is in absolute
rate units per square-root year (50 bp = 0.005). Lognormal volatility is
relative per square-root year (20% = 0.20). Expiry is a year fraction.

The caller supplies the discount factor, or the discounted fixed-leg annuity
including notional for a physically settled swaption, as `pv_factor`. With
the default factor of one the functions return a forward premium. The caller
is responsible for the curve, day count, schedules and settlement convention.

References
----------
Bachelier (1900), Théorie de la spéculation, doi:10.24033/asens.476.
Black (1976), The pricing of commodity contracts, doi:10.1016/0304-405X(76)90024-6.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import erf, ndtr


def _pricing_inputs(forward, strike, expiry, volatility, pv_factor):
    values = np.broadcast_arrays(*(
        np.asarray(value, dtype=float)
        for value in (forward, strike, expiry, volatility, pv_factor)
    ))
    if any(not np.isfinite(value).all() for value in values):
        raise ValueError("pricing inputs must be finite")
    forward, strike, expiry, volatility, pv_factor = values
    if np.any((expiry < 0) | (volatility < 0) | (pv_factor < 0)):
        raise ValueError("expiry, volatility and pv_factor must be non-negative")
    with np.errstate(over="ignore"):
        standard_deviation = volatility * np.sqrt(expiry)
        spread = forward - strike
    if not (np.isfinite(standard_deviation).all() and np.isfinite(spread).all()):
        raise ValueError("standard deviation and forward less strike must be finite")
    return forward, strike, spread, standard_deviation, pv_factor


def _option_value(spread, time_value, pv_factor, option_type):
    if option_type == "put":
        spread = -spread
    elif option_type != "call":
        raise ValueError("option_type must be 'call' or 'put'")
    return (pv_factor * (np.maximum(spread, 0.0) + np.maximum(time_value, 0.0)))[()]


def bachelier_price(
    forward: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    volatility: ArrayLike,
    option_type: Literal["call", "put"] = "call",
    *,
    pv_factor: ArrayLike = 1.0,
) -> np.float64 | NDArray[np.float64]:
    """Price a European option with normal volatility, including negative rates."""
    _, _, spread, stddev, pv = _pricing_inputs(forward, strike, expiry, volatility, pv_factor)
    distance = np.abs(spread)
    tail = np.full_like(stddev, -np.inf)
    with np.errstate(over="ignore"):
        np.divide(-distance, stddev, out=tail, where=stddev > 0)
        density = np.exp(-0.5 * np.square(tail)) / np.sqrt(2 * np.pi)
    time_value = stddev * density - distance * ndtr(tail)
    return _option_value(spread, time_value, pv, option_type)


def shifted_black76_price(
    forward: ArrayLike,
    strike: ArrayLike,
    expiry: ArrayLike,
    volatility: ArrayLike,
    option_type: Literal["call", "put"] = "call",
    *,
    shift: ArrayLike = 0.0,
    pv_factor: ArrayLike = 1.0,
) -> np.float64 | NDArray[np.float64]:
    """Price a European option on a shifted forward with lognormal volatility.

    The shift is applied to both rates. Their shifted values must be positive.
    """
    forward, strike, spread, stddev, pv = _pricing_inputs(
        forward, strike, expiry, volatility, pv_factor
    )
    shift = np.asarray(shift, dtype=float)
    with np.errstate(over="ignore"):
        low = np.minimum(forward, strike) + shift
        high = np.maximum(forward, strike) + shift
    if np.any((low <= 0) | ~np.isfinite(low) | ~np.isfinite(high)):
        raise ValueError("shifted forward and strike must be positive and finite")
    with np.errstate(over="ignore"):
        log_ratio = np.log1p(np.abs(spread) / low)
        if np.isinf(log_ratio).any():
            log_ratio = np.where(
                np.isinf(log_ratio), np.log(high) - np.log(low), log_ratio
            )
        scaled = np.full_like(log_ratio, -np.inf)
        np.divide(-log_ratio, stddev, out=scaled, where=stddev > 0)

    # Price the out-of-the-money option, then recover the other side by parity.
    half_stddev = 0.5 * stddev
    time_value = low * ndtr(scaled + half_stddev) - high * ndtr(scaled - half_stddev)
    # The exact ATM limit also avoids subtracting nearly equal CDFs at low volatility.
    time_value = np.where(spread == 0, low * erf(half_stddev / np.sqrt(2)), time_value)
    return _option_value(spread, time_value, pv, option_type)
