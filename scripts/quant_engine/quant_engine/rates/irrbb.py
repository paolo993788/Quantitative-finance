"""Interest-rate risk in the banking book: scenarios and changes in value and in income.

- The six standardised scenarios of the Basel Committee (2016) and the floor of the EBA guidelines
  (EBA/GL/2022/14) for the rates after the shock.
- Changes in the economic value of equity (EVE), the present value of the net cash flows, and in the
  net interest income (NII).

Rates and shocks are decimals, continuously compounded; maturities are in years.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .cashflows import present_value

# Shock sizes for the euro: Basel Committee (2016), Interest rate risk in the banking book, Annex 2.
PARALLEL, SHORT, LONG = 0.020, 0.025, 0.010
SCENARIOS = [
    "parallel up",
    "parallel down",
    "steepener",
    "flattener",
    "short rates up",
    "short rates down",
]

# --------------------------------------------------------------------------- scenarios


def bcbs_scenarios(maturities) -> dict:
    """Changes in the rates in the six standardised scenarios.

    With the short-rate shock S = 2.5% e^{-t/4} and the long-rate shock L = 1% (1 - e^{-t/4}), the
    steepener is -0.65 |S| + 0.9 |L| and the flattener 0.8 |S| - 0.6 |L|.
    """
    t = np.asarray(maturities, dtype=float)
    short = SHORT * np.exp(-t / 4.0)
    long = LONG * (1.0 - np.exp(-t / 4.0))
    shocks = (
        np.full_like(t, PARALLEL),
        np.full_like(t, -PARALLEL),
        -0.65 * np.abs(short) + 0.9 * np.abs(long),
        0.8 * np.abs(short) - 0.6 * np.abs(long),
        short,
        -short,
    )
    return dict(zip(SCENARIOS, shocks))


def eba_floor(maturities, base_rates=None) -> np.ndarray:
    """Lowest rates after a shock: -150 bp at once, rising by 3 bp a year to zero at 50 years.

    Where the rates before the shock are already lower, they are the floor.
    """
    t = np.asarray(maturities, dtype=float)
    floor = np.minimum(-0.015 + 0.0003 * t, 0.0)
    return floor if base_rates is None else np.minimum(floor, np.asarray(base_rates, dtype=float))


def shocked_rates(maturities, base_rates, shock, floor=True) -> np.ndarray:
    """Rates after a shock, not below the `eba_floor`."""
    base = np.asarray(base_rates, dtype=float)
    rates = base + np.asarray(shock, dtype=float)
    return np.maximum(rates, eba_floor(maturities, base)) if floor else rates


# --------------------------------------------------------------------------- value and income


def delta_eve(cashflows, zero_rate, floor: bool = True) -> pd.Series:
    """Change in the economic value of equity in each scenario.

    `cashflows(scenario)` returns times and net amounts in a scenario, None for the base case,
    because they can depend on it, for example through prepayments. `zero_rate` maps times to base
    zero rates.
    """
    times, amounts = cashflows(None)
    value = present_value(times, amounts, zero_rate(np.asarray(times, dtype=float)))
    changes = {}
    for name in SCENARIOS:
        times, amounts = cashflows(name)
        t = np.asarray(times, dtype=float)
        rates = shocked_rates(t, zero_rate(t), bcbs_scenarios(t)[name], floor)
        changes[name] = present_value(t, amounts, rates) - value
    return pd.Series(changes, name="change in EVE")


def delta_nii(times, notionals, shock, horizon: float = 1.0) -> float:
    """Change in the net interest income over `horizon` years, with a constant balance sheet.

    Method of the repricing gap: from the time of its repricing to the horizon a position earns, or
    pays if its notional is negative, the change in the rates given by `shock` at that time.
    """
    t, n = np.asarray(times, dtype=float), np.asarray(notionals, dtype=float)
    inside = t < horizon
    t, n = t[inside], n[inside]
    return float(np.sum(n * np.asarray(shock(t)) * (horizon - t)))
