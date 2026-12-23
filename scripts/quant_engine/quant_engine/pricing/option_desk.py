"""Case study: a bank sells an option on the euro to an exporter and hedges it every day.

The desk forecasts volatility with a GJR-GARCH-t model of the exchange rate, sells a call on the
euro struck at the forward and hedges it at the volatility of its quote. The profit and loss are
simulated under three models of the exchange rate:

- "GBM": constant volatility, equal to the forecast;
- "Heston": stochastic volatility with the level, the persistence and the variability of the
  conditional variances of the GARCH model;
- "GARCH-FHS": the GARCH model with shocks drawn from its standardised residuals (filtered
  historical simulation).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..rates.curves import SvenssonCurve
from ..risk import garch
from ..risk.measures import DAYS, annual_volatility
from . import hedging

MODELS = ("GBM", "Heston", "GARCH-FHS")
ASSUMED_RATES = {"USD": 0.040, "EUR": 0.020}  # used only if the official ones cannot be downloaded


def interest_rates(source, date: str, years: float) -> dict:
    """Rates of the dollar and of the euro on a date, continuously compounded.

    `source` is `data` or `data.synthetic`: the dollar pays the rate of the 3-month Treasury bill,
    the euro the zero rate of the AAA curve at the maturity.
    """

    def dollar():
        return np.log1p(source.treasury_bill_rate(end=date).iloc[-1] / 100.0)

    def euro():
        month = f"{date[:7]}-01"
        curve = SvenssonCurve.from_series(source.svensson_parameters(month, date).iloc[-1])
        return curve.zero_rate(years)

    rates = {}
    for name, load in (("USD", dollar), ("EUR", euro)):
        try:
            rates[name] = float(load())
        except (OSError, KeyError, ValueError) as error:
            rates[name] = ASSUMED_RATES[name]
            text = f"{name} rate not available ({error}): assumed {ASSUMED_RATES[name]:.2%}"
            warnings.warn(text, RuntimeWarning, stacklevel=2)
    return rates


@dataclass(frozen=True)
class OptionDesk:
    """The option sold, the market data and the volatility model behind its price."""

    spot: float  # US dollars for one euro
    rate_usd: float
    rate_eur: float
    fit: garch.GarchResult
    variances: np.ndarray  # conditional variance of every day and of the next one, percent squared
    shocks: np.ndarray  # standardised residuals
    days: int = 126  # to the expiry
    notional: float = 10_000_000  # euro
    cost_rate: float = 0.5e-4  # of the traded amount: interbank half spread plus fees
    n_paths: int = 200_000
    seed: int = 20251231

    @classmethod
    def from_history(cls, rates: pd.Series, usd: float, eur: float, **options) -> OptionDesk:
        """Desk on the last day of a history of the dollar rate of the euro."""
        returns = 100 * np.log(rates).diff().dropna()
        fit = garch.fit(returns, "gjr", "t")
        variances = garch.conditional_variance(returns, fit.params, "gjr", "t")
        shocks = (returns.to_numpy() - fit.params["mu"]) / np.sqrt(variances[:-1])
        return cls(float(rates.iloc[-1]), usd, eur, fit, variances, shocks, **options)

    # ----------------------------------------------------------------------- contract

    @property
    def years(self) -> float:
        """Life of the option."""
        return self.days / DAYS

    @property
    def strike(self) -> float:
        """Forward rate at the expiry."""
        return float(self.spot * np.exp((self.rate_usd - self.rate_eur) * self.years))

    def price(self, volatility: float) -> dict:
        """Price in dollars for one euro and Greeks at a volatility (Garman-Kohlhagen)."""
        contract = (self.spot, self.strike, self.years, self.rate_usd, self.rate_eur)
        return hedging.garman_kohlhagen(*contract, volatility)

    # ----------------------------------------------------------------------- volatility

    @property
    def next_variance(self) -> float:
        """Conditional variance of the next day, percent squared."""
        return float(self.variances[-1])

    @property
    def long_run_variance(self) -> float:
        """Unconditional daily variance, percent squared."""
        return self.fit.params["omega"] / (1 - self.fit.persistence)

    @property
    def fair_volatility(self) -> float:
        """Average volatility expected over the life of the option, a year."""
        ahead = np.arange(self.days)
        excess = self.next_variance - self.long_run_variance
        path = self.long_run_variance + self.fit.persistence**ahead * excess
        return float(annual_volatility(path.mean()) / 100)

    def heston_parameters(self) -> tuple:
        """(v0, kappa, theta, sigma, rho) that match the conditional variances, annualised."""
        annual = self.variances * DAYS / 1e4
        kappa = np.log(2) / (self.fit.half_life / DAYS)
        theta = self.long_run_variance * DAYS / 1e4
        sigma = np.sqrt(2 * kappa * annual.var() / theta)
        return float(annual[-1]), kappa, theta, float(sigma), 0.0

    # ----------------------------------------------------------------------- hedge

    def hedge(
        self, model="GARCH-FHS", volatility=None, rebalance_every=1, first_variance=None
    ) -> dict:
        """P&L of every path, costs and premium for the whole notional, in euro.

        The option is sold and hedged at `volatility`, by default the fair one. The hedge is
        adjusted every `rebalance_every` days, never if it is zero. `first_variance` replaces the
        conditional variance of the next day in the GARCH model.
        """
        volatility, drift = volatility or self.fair_volatility, self.rate_usd - self.rate_eur
        p, start = self.fit.params, first_variance or self.next_variance
        scenario = {
            "GBM": {"dynamics": "gbm", "sigma": self.fair_volatility},
            "Heston": {"dynamics": "heston", "heston": self.heston_parameters()},
            "GARCH-FHS": {
                "dynamics": "garch_fhs",
                "garch": (100 * drift / DAYS, p["omega"], p["alpha"], p["gamma"], p["beta"], start),
                "residuals": self.shocks,
            },
        }[model]
        contract = (self.spot, self.strike, self.years, self.rate_usd, self.rate_eur)
        run = hedging.simulate(
            *contract,
            volatility,
            volatility,
            n_steps=self.days,
            rebalance_every=rebalance_every,
            cost_rate=self.cost_rate,
            mu=drift,
            n_paths=self.n_paths,
            seed=self.seed,
            **scenario,
        )
        scale = self.notional / self.spot  # from dollars for one euro to euro for the notional
        return {name: run[name] * scale for name in ("pnl", "costs", "premium")}
