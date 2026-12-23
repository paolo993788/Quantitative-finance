"""Value at risk and expected shortfall of a portfolio, and statistics of its returns."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

DAYS = 252  # trading days in a year
HISTORY = 500  # days of the historical simulation
MODELS = ("HS", "GARCH-N", "GJR-t", "FHS")

# --------------------------------------------------------------------------- returns


def currency_returns(rates: pd.DataFrame) -> pd.DataFrame:
    """Daily log-returns in percent of holding each currency, for an investor in euro.

    `rates` are units of currency for one euro. The last column is the portfolio with equal weights,
    whose simple return is the average of those of the currencies.
    """
    simple = rates.shift(1) / rates - 1.0
    simple["portfolio"] = simple.mean(axis=1)
    return (100 * np.log1p(simple)).dropna()


def annual_volatility(variance):
    """Volatility a year, in percent, from a daily variance in percent squared."""
    return np.sqrt(variance * DAYS)


def ljung_box(x, lags: int = 20) -> tuple:
    """Statistic of the test of no autocorrelation up to `lags`, and its p-value."""
    x = np.asarray(x) - np.mean(x)
    n, k = x.size, np.arange(1, lags + 1)
    autocorrelation = np.array([np.sum(x[lag:] * x[:-lag]) for lag in k]) / np.sum(x * x)
    q = n * (n + 2) * np.sum(autocorrelation**2 / (n - k))
    return q, stats.chi2.sf(q, lags)


def describe(returns: pd.DataFrame) -> pd.DataFrame:
    """Moments, extremes and tests of normality and autocorrelation, one row for each column."""
    rows = {}
    for name, x in returns.items():
        rows[name] = {
            "ann. volatility (%)": annual_volatility(x.var()),
            "skewness": stats.skew(x),
            "excess kurtosis": stats.kurtosis(x),
            "min (%)": x.min(),
            "max (%)": x.max(),
            "Jarque-Bera p": stats.jarque_bera(x).pvalue,
            "Ljung-Box(20) r p": ljung_box(x)[1],
            "Ljung-Box(20) r^2 p": ljung_box(x**2)[1],
        }
    return pd.DataFrame(rows).T


# --------------------------------------------------------------------------- parametric measures


def normal_var_es(mu, sigma, alpha) -> tuple:
    """VaR and ES of a normal return."""
    z = stats.norm.ppf(alpha)
    var = -(mu + sigma * z)
    es = -mu + sigma * stats.norm.pdf(z) / alpha
    return var, es


def student_t_var_es(mu, sigma, nu, alpha) -> tuple:
    """VaR and ES of a Student-t return with volatility `sigma` and `nu` degrees of freedom.

    McNeil, Frey and Embrechts (2015), Example 2.15.
    """
    nu = np.asarray(nu, dtype=float)
    t = stats.t.ppf(alpha, nu)
    scale = np.sqrt((nu - 2.0) / nu)
    var = -(mu + sigma * scale * t)
    es_std = stats.t.pdf(t, nu) / alpha * (nu + t**2) / (nu - 1.0)
    es = -mu + sigma * scale * es_std
    return var, es


# --------------------------------------------------------------------------- historical simulation


def historical_var_es(sample, alpha: float) -> tuple:
    """VaR and ES of a sample of returns."""
    x = np.asarray(sample, dtype=float)
    q = np.quantile(x, alpha)
    return -q, -x[x <= q].mean()


def overlapping_returns(returns: pd.Series, horizon: int) -> pd.Series:
    """Sum of the log-returns of `horizon` consecutive days, labelled with the last one."""
    return returns.rolling(horizon).sum().dropna()


def rolling_var_es(returns: pd.Series, window: int, alpha: float, horizon: int = 1) -> pd.DataFrame:
    """VaR and ES over the last `window` returns up to each date, included.

    With a `horizon` the returns are overlapping sums over that number of days. As a forecast for
    the next day the table must be shifted by one row.
    """
    x = overlapping_returns(returns, horizon) if horizon > 1 else returns
    windows = np.lib.stride_tricks.sliding_window_view(x.to_numpy(dtype=float), window)
    values = [historical_var_es(sample, alpha) for sample in windows]
    return pd.DataFrame(values, index=x.index[window - 1 :], columns=["var", "es"])


# --------------------------------------------------------------------------- model comparison


def forecasts(returns: pd.Series, normal: pd.DataFrame, gjr: pd.DataFrame, alpha: float) -> dict:
    """One-day VaR and ES of four models at a tail probability, in two tables by date and model.

    - HS: historical simulation over the last `HISTORY` days;
    - GARCH-N and GJR-t: GARCH with normal shocks and GJR-GARCH with Student-t shocks;
    - FHS: historical simulation filtered with the volatility of the GJR-t model.

    `normal` and `gjr` are the `garch.rolling_forecast` of the two models, `gjr` with `alpha` among
    its tail probabilities.
    """
    history = rolling_var_es(returns, HISTORY, alpha).shift(1).reindex(gjr.index)
    pairs = {
        "HS": (history["var"], history["es"]),
        "GARCH-N": normal_var_es(normal["mu"], normal["sigma"], alpha),
        "GJR-t": student_t_var_es(gjr["mu"], gjr["sigma"], gjr["nu"], alpha),
        "FHS": (gjr[f"fhs_var_{alpha:g}"], gjr[f"fhs_es_{alpha:g}"]),
    }
    return {
        measure: pd.DataFrame({name: pair[k] for name, pair in pairs.items()}, index=gjr.index)
        for k, measure in enumerate(("var", "es"))
    }
