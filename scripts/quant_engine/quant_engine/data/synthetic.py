"""Synthetic stand-ins for the official data, with the same functions and the same columns.

The tests use them, and the notebooks in offline mode (QUANT_ENGINE_DATA_MODE=synthetic). The values
are illustrative and must not be read as market data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..risk import garch

# Parameters of the same order of magnitude as a euro area AAA curve, not an official observation.
SVENSSON = {"BETA0": 2.6, "BETA1": -0.6, "BETA2": -1.2, "BETA3": 1.5, "TAU1": 1.8, "TAU2": 12.0}
CURRENCIES = {  # currency: weight of the common factor and level, in units for one euro
    "USD": (0.5, 1.10),
    "GBP": (0.6, 0.85),
    "JPY": (0.4, 150.0),
    "CHF": (0.3, 1.05),
}
VOLATILITY = {"mu": 0.0, "omega": 0.01, "alpha": 0.03, "gamma": 0.03, "beta": 0.94, "nu": 7.0}


def fx_rates(currencies=tuple(CURRENCIES), start=None, end=None, seed=2024) -> pd.DataFrame:
    """Exchange rates on business days, driven by GJR-GARCH-t shocks with a common factor."""
    dates = pd.bdate_range(start or "2000-01-03", end or "2025-12-31")
    n = len(dates)
    factor = garch.simulate(VOLATILITY, n, seed)
    columns = {}
    for k, (name, (weight, level)) in enumerate(CURRENCIES.items(), start=1):
        own = garch.simulate(VOLATILITY, n, seed + 17 * k)
        returns = (weight * factor + np.sqrt(1 - weight**2) * own) / 100.0
        columns[name] = level * np.exp(np.cumsum(returns))
    frame = pd.DataFrame(columns, index=dates)[list(currencies)]
    frame.attrs["source"] = f"synthetic GJR-GARCH-t rates (seed {seed}), not official data"
    return frame


def svensson_parameters(start: str, end: str, seed=2024) -> pd.DataFrame:
    """Daily parameters with betas that revert to their mean, on business days."""
    dates = pd.bdate_range(start, end)
    rng = np.random.default_rng(seed)
    mean = np.array([3.0, -1.5, -2.0, 2.0])
    size = np.array([0.035, 0.045, 0.09, 0.11])
    persistence = 1.0 - 1.0 / 750.0
    betas = np.empty((len(dates), 4))
    betas[0] = list(SVENSSON.values())[:4]
    for t in range(1, len(dates)):
        shock = size * rng.standard_normal(4)
        betas[t] = mean + persistence * (betas[t - 1] - mean) + shock
    frame = pd.DataFrame(betas, index=dates, columns=list(SVENSSON)[:4])
    frame = frame.assign(TAU1=SVENSSON["TAU1"], TAU2=SVENSSON["TAU2"])
    frame.attrs["source"] = f"synthetic Svensson parameters (seed {seed}), not official data"
    return frame


def treasury_bill_rate(start=None, end=None) -> pd.Series:
    """A rate of 4% on every business day."""
    dates = pd.bdate_range(start or "2000-01-03", end or "2025-12-31", name="date")
    rate = pd.Series(4.0, index=dates, name="DTB3")
    rate.attrs["source"] = "synthetic constant rate, not official data"
    return rate
