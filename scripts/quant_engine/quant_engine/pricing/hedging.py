"""Dealer's view of an option sale: discrete delta hedging and its costs.

The C++ engine simulates the profit and loss of a short European option that is delta-hedged in
discrete time (cpp/hedging.hpp). This module wraps it and adds the statistics used to set a price: a
desk that sells an option needs a premium that covers the expected cost of the hedge plus a buffer
for the tail of the P&L distribution.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from .. import require_cpp


def garman_kohlhagen(S, K, T, r_dom, r_for, sigma, option_type="call") -> dict:
    """Price and Greeks of a currency option: Black-Scholes with the foreign rate as yield."""
    return require_cpp().bs_price_greeks(S, K, T, r_dom, r_for, sigma, option_type)


def simulate(
    S0,
    K,
    T,
    r_dom,
    r_for,
    sigma_price,
    sigma_hedge,
    option_type="call",
    n_steps=126,
    rebalance_every=1,
    cost_rate=0.0,
    dynamics="gbm",
    mu=0.0,
    sigma=0.1,
    heston=(),
    garch=(),
    residuals=(),
    n_paths=100_000,
    seed=12345,
    n_threads=0,
) -> dict:
    """P&L of one short option, for each unit of notional, discounted to today.

    The option is sold at the volatility `sigma_price` and hedged at `sigma_hedge` every
    `rebalance_every` steps, never if it is zero. The underlying follows one of these `dynamics`:

    - "gbm", with drift `mu` and volatility `sigma`;
    - "heston", with drift `mu` and `heston` = (v0, kappa, theta, sigma, rho);
    - "garch_fhs", with `garch` = (mu, omega, alpha, gamma, beta, first variance), in percent, and
      shocks drawn from the standardised `residuals`.
    """
    contract = (S0, K, T, r_dom, r_for, option_type, sigma_price, sigma_hedge)
    hedge = (n_steps, rebalance_every, cost_rate)
    parameters = (np.asarray(values, dtype=float) for values in (heston, garch, residuals))
    process = (dynamics, mu, sigma, *parameters)
    return require_cpp().hedge_simulation(*contract, *hedge, *process, n_paths, seed, n_threads)


def pnl_summary(pnl) -> dict:
    """Mean, dispersion and tail of a sample of P&L, where losses are negative."""
    x = np.asarray(pnl, dtype=float)
    q01, q025, q05 = np.quantile(x, [0.01, 0.025, 0.05])
    return {
        "mean": x.mean(),
        "std. dev.": x.std(ddof=1),
        "MC s.e.": x.std(ddof=1) / math.sqrt(x.size),
        "P(loss)": np.mean(x < 0),
        "VaR 95%": -q05,
        "VaR 99%": -q01,
        "ES 97.5%": -x[x <= q025].mean(),
    }


def comparison_table(runs: dict) -> pd.DataFrame:
    """`pnl_summary`, premium and mean costs of several results of `simulate`, one row for each."""
    rows = {}
    for name, run in runs.items():
        others = {"premium": run["premium"], "mean costs": np.mean(run["costs"])}
        rows[name] = pnl_summary(run["pnl"]) | others
    return pd.DataFrame(rows).T


def derman_kamal_std(S, K, T, r_dom, r_for, sigma, n_rebalances) -> float:
    """Approximate standard deviation of the hedging error with n rebalances.

    Kamal and Derman (1999): sqrt(pi / 4) * vega * sigma / sqrt(n).
    """
    vega = garman_kohlhagen(S, K, T, r_dom, r_for, sigma)["vega"]
    return math.sqrt(math.pi / 4.0) * vega * sigma / math.sqrt(n_rebalances)
