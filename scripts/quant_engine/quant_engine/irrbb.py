"""Interest-rate risk in the banking book (IRRBB).

* The six standardised shock scenarios of the Basel Committee (2016) and the post-shock floor of the EBA guidelines
  (EBA/GL/2022/14).
* Changes in the economic value of equity (EVE) and in net interest income (NII).
* Cash flows of the usual positions: bullets, annuities, mortgages with prepayments, non-maturity deposits and swaps.

Units: rates and shocks as decimals, continuously compounded; maturities in years.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

# Basel Committee (2016), Interest rate risk in the banking book, Annex 2: shock sizes for the euro.
EUR_SHOCKS = {"parallel": 0.020, "short": 0.025, "long": 0.010}


def bcbs_scenarios(maturities, parallel=EUR_SHOCKS["parallel"], short=EUR_SHOCKS["short"], long=EUR_SHOCKS["long"]) -> dict:
    """Rate changes (decimals) of the six standardised scenarios at the given maturities (years).

    Short-rate shock S e^{-t/4}, long-rate shock L (1 - e^{-t/4}); steepener -0.65|S(t)| + 0.9|L(t)|,
    flattener +0.8|S(t)| - 0.6|L(t)|.
    """
    t = np.asarray(maturities, dtype=float)
    s = short * np.exp(-t / 4.0)
    lg = long * (1.0 - np.exp(-t / 4.0))
    return {"parallel up": np.full_like(t, parallel), "parallel down": np.full_like(t, -parallel),
            "steepener": -0.65 * np.abs(s) + 0.9 * np.abs(lg), "flattener": 0.8 * np.abs(s) - 0.6 * np.abs(lg),
            "short rates up": s, "short rates down": -s}


def eba_floor(maturities, base_rates=None) -> np.ndarray:
    """Post-shock floor of EBA/GL/2022/14: -150 bp at the shortest maturity, rising by 3 bp a year to 0%
    at 50 years; where observed rates are already lower, the observed rate is the floor."""
    t = np.asarray(maturities, dtype=float)
    floor = np.minimum(-0.015 + 0.0003 * t, 0.0)
    if base_rates is not None:
        floor = np.minimum(floor, np.asarray(base_rates, dtype=float))
    return floor


def present_value(times, amounts, zero_rates) -> float:
    """Present value of cash flows discounted at continuously compounded zero rates (decimals)."""
    times, amounts, zero_rates = (np.asarray(a, dtype=float) for a in (times, amounts, zero_rates))
    return float(np.sum(amounts * np.exp(-zero_rates * times)))


def delta_eve(times, net_amounts, base_rates, scenarios: dict, floor=True) -> pd.Series:
    """Change in the economic value of equity (present value of net cash flows) under each scenario."""
    base_rates = np.asarray(base_rates, dtype=float)
    pv0 = present_value(times, net_amounts, base_rates)
    out = {}
    for name, shock in scenarios.items():
        shocked = base_rates + np.asarray(shock, dtype=float)
        if floor:
            shocked = np.maximum(shocked, eba_floor(times, base_rates))
        out[name] = present_value(times, net_amounts, shocked) - pv0
    return pd.Series(out, name="change in EVE")


def bullet_cashflows(notional: float, coupon: float, years: float, freq: int = 1):
    """Times and amounts of a fixed-rate bullet instrument (coupon as a decimal)."""
    n = int(round(years * freq))
    times = np.arange(1, n + 1) / freq
    amounts = np.full(n, notional * coupon / freq)
    amounts[-1] += notional
    return times, amounts


def annuity_cashflows(notional: float, rate: float, years: float, freq: int = 12):
    """Times and amounts of a fully amortising fixed-rate loan with constant instalments."""
    n = int(round(years * freq))
    r = rate / freq
    payment = notional * r / (1 - (1 + r) ** -n) if r != 0 else notional / n
    return np.arange(1, n + 1) / freq, np.full(n, payment)


def mortgage_cashflows(notional: float, rate: float, years: float, cpr: float = 0.0, freq: int = 12):
    """Level-payment mortgage pool with a constant prepayment rate (CPR, annual decimal).

    Each period the scheduled instalment is recomputed on the outstanding balance and a fraction
    SMM = 1 - (1 - CPR)^(1/freq) of the balance after scheduled amortisation is prepaid, so that the balance is the
    scheduled one times the share of the pool that has not prepaid. Returns times, total cash flows and principal
    repaid (scheduled + prepaid).
    """
    n = int(round(years * freq))
    r = rate / freq
    growth = math.log1p(r)
    k = np.arange(n + 1)
    # Balance of the loan without prepayments times the share that has not prepaid: (1 - SMM)^k = (1 - CPR)^(k / freq).
    scheduled = np.expm1((k - n) * growth) / math.expm1(-n * growth) if r != 0 else 1.0 - k / n
    balance = notional * scheduled * (1.0 - cpr) ** (k / freq)
    principal = -np.diff(balance)
    return k[1:] / freq, principal + r * balance[:-1], principal


def non_maturity_deposit_cashflows(balance: float, core_share: float, core_years: float, freq: int = 12):
    """Behavioural slotting of non-maturity deposits: the non-core part runs off overnight, the core
    part evenly over `core_years` (average maturity core_years / 2 plus half a period)."""
    n = int(round(core_years * freq))
    times = np.concatenate([[1.0 / 365.0], np.arange(1, n + 1) / freq])
    amounts = np.concatenate([[balance * (1.0 - core_share)], np.full(n, balance * core_share / n)])
    return times, amounts


def par_swap_rate(zero_rate, years: float, freq: int = 1) -> float:
    """Par rate of a fixed-for-floating swap; `zero_rate` maps maturities (years) to continuously
    compounded zero rates (decimals)."""
    times = np.arange(1, int(round(years * freq)) + 1) / freq
    discount = np.exp(-np.asarray(zero_rate(times)) * times)
    return float((1.0 - discount[-1]) / (discount.sum() / freq))


def payer_swap_cashflows(notional: float, fixed_rate: float, years: float, zero_rate, reset: float = 0.25,
                         freq: int = 1):
    """Pay-fixed swap as cash flows: the floating leg is worth par at the next reset (its current coupon
    is set so that it is worth `notional` today); the fixed leg is a short fixed-rate bullet."""
    t_fix, a_fix = bullet_cashflows(notional, fixed_rate, years, freq)
    float_amount = notional * math.exp(float(zero_rate(np.array([reset]))[0]) * reset)
    return np.concatenate([[reset], t_fix]), np.concatenate([[float_amount], -a_fix])


def delta_nii(repricing_times, notionals, betas, shock, horizon: float = 1.0) -> float:
    """Change in net interest income over `horizon` years, constant balance sheet, repricing-gap method.

    Positions repricing at time t < horizon earn (assets, positive notionals) or pay (liabilities, negative)
    beta x shock(t) for the rest of the horizon; `shock` maps times to rate changes (decimals).
    """
    t = np.asarray(repricing_times, dtype=float)
    n = np.asarray(notionals, dtype=float)
    b = np.broadcast_to(np.asarray(betas, dtype=float), t.shape)
    inside = t < horizon
    return float(np.sum(n[inside] * b[inside] * np.asarray(shock(t[inside])) * (horizon - t[inside])))


def delta_eve_book(cashflows, zero_rate, scenario_names=None, floor: bool = True) -> pd.Series:
    """Change in EVE when cash flows depend on the scenario (for example through prepayments).

    `cashflows(name)` returns (times, net amounts) for scenario `name` (None for the base case);
    `zero_rate` maps times to continuously compounded base zero rates (decimals).
    """
    t0, a0 = cashflows(None)
    pv0 = present_value(t0, a0, zero_rate(np.asarray(t0, dtype=float)))
    names = scenario_names or list(bcbs_scenarios([1.0]))
    out = {}
    for name in names:
        t, a = cashflows(name)
        t = np.asarray(t, dtype=float)
        base = np.asarray(zero_rate(t), dtype=float)
        shocked = base + bcbs_scenarios(t)[name]
        if floor:
            shocked = np.maximum(shocked, eba_floor(t, base))
        out[name] = present_value(t, a, shocked) - pv0
    return pd.Series(out, name="change in EVE")
