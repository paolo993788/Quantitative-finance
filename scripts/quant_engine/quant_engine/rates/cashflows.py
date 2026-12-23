"""Cash flows of loans, deposits and swaps, and their present value.

Every generator returns the times, in years, and the amounts of the cash flows. Rates are decimals;
those used to discount are zero rates, continuously compounded.
"""

from __future__ import annotations

import math

import numpy as np


def present_value(times, amounts, zero_rates) -> float:
    """Present value of cash flows, discounted at the zero rates of their times."""
    arrays = (np.asarray(a, dtype=float) for a in (times, amounts, zero_rates))
    times, amounts, zero_rates = arrays
    return float(np.sum(amounts * np.exp(-zero_rates * times)))


def bullet(notional: float, coupon: float, years: float, freq: int = 1) -> tuple:
    """Bond that pays `freq` coupons a year and the notional at the end."""
    n = int(round(years * freq))
    amounts = np.full(n, notional * coupon / freq)
    amounts[-1] += notional
    return np.arange(1, n + 1) / freq, amounts


def annuity(notional: float, rate: float, years: float, freq: int = 12) -> tuple:
    """Loan repaid with constant instalments."""
    n = int(round(years * freq))
    r = rate / freq
    payment = notional * r / (1 - (1 + r) ** -n) if r != 0 else notional / n
    return np.arange(1, n + 1) / freq, np.full(n, payment)


def mortgages(
    notional: float, rate: float, years: float, cpr: float = 0.0, freq: int = 12
) -> tuple:
    """Pool of mortgages with constant instalments and a constant prepayment rate, `cpr`, a year.

    Each period the scheduled instalment is recomputed on the outstanding balance and a fraction SMM
    = 1 - (1 - CPR)^(1/freq) of the balance after scheduled amortisation is prepaid, so that the
    balance is the scheduled one times the share of the pool that has not prepaid. Returns the
    principal repaid, scheduled and prepaid, besides times and total cash flows.
    """
    n = int(round(years * freq))
    r = rate / freq
    growth = math.log1p(r)
    k = np.arange(n + 1)
    # Balance without prepayments, times the share left: (1 - SMM)^k = (1 - CPR)^(k / freq).
    flat = 1.0 - k / n
    scheduled = np.expm1((k - n) * growth) / math.expm1(-n * growth) if r != 0 else flat
    balance = notional * scheduled * (1.0 - cpr) ** (k / freq)
    principal = -np.diff(balance)
    return k[1:] / freq, principal + r * balance[:-1], principal


def deposits(balance: float, core_share: float, core_years: float, freq: int = 12) -> tuple:
    """Behavioural slotting of deposits without maturity.

    The part that is not core runs off overnight, the core part evenly over `core_years`: its
    average maturity is half of them plus half a period.
    """
    n = int(round(core_years * freq))
    times = np.concatenate([[1.0 / 365.0], np.arange(1, n + 1) / freq])
    core = np.full(n, balance * core_share / n)
    return times, np.concatenate([[balance * (1.0 - core_share)], core])


# --------------------------------------------------------------------------- swaps


def par_swap_rate(zero_rate, years: float, freq: int = 1) -> float:
    """Par rate of a swap of fixed against floating; `zero_rate` maps maturities to zero rates."""
    times = np.arange(1, int(round(years * freq)) + 1) / freq
    discount = np.exp(-np.asarray(zero_rate(times)) * times)
    return float((1.0 - discount[-1]) / (discount.sum() / freq))


def payer_swap(
    notional: float, fixed_rate: float, years: float, zero_rate, reset: float = 0.25, freq: int = 1
) -> tuple:
    """Swap that pays the fixed rate, or receives it if the notional is negative.

    The floating leg is worth par at the next reset, and its current coupon is such that it is worth
    the notional today. The fixed leg is a short bullet.
    """
    times, fixed = bullet(notional, fixed_rate, years, freq)
    floating = notional * math.exp(float(zero_rate(np.array([reset]))[0]) * reset)
    return np.concatenate([[reset], times]), np.concatenate([[floating], -fixed])
