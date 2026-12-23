"""Market-risk capital: internal models of FRTB and of Basel 2.5."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .measures import overlapping_returns, rolling_var_es

# Multipliers by number of exceptions of the 99% VaR in the last 250 days. In the yellow zone:
FRTB_MULTIPLIER = {5: 1.70, 6: 1.76, 7: 1.83, 8: 1.88, 9: 1.92}  # Basel Committee, MAR99
BASEL25_MULTIPLIER = {5: 3.40, 6: 3.50, 7: 3.65, 8: 3.75, 9: 3.85}  # 3 plus the plus factor of 1996


def frtb_multiplier(exceptions: int) -> float:
    """Multiplier of the expected shortfall in FRTB: 1.5 in the green zone, 2 in the red one."""
    return 1.5 if exceptions <= 4 else FRTB_MULTIPLIER.get(exceptions, 2.0)


def basel25_multiplier(exceptions: int) -> float:
    """Multiplier of the VaR in Basel 2.5: 3 in the green zone, 4 in the red one."""
    return 3.0 if exceptions <= 4 else BASEL25_MULTIPLIER.get(exceptions, 4.0)


def stressed_period(returns: pd.Series, horizon=10, window=250, alpha=0.025) -> dict:
    """Twelve months with the largest ES over `horizon` days: `start`, `end`, `var` and `es`."""
    rolling = rolling_var_es(returns, window, alpha, horizon)
    end = rolling["es"].idxmax()
    dates = overlapping_returns(returns, horizon).index
    start = dates[dates.get_loc(end) - window + 1]
    return {"start": start, "end": end, **rolling.loc[end].to_dict()}


def capital_charge(series: pd.Series, multiplier: float, averaging_days=60) -> float:
    """Larger of the latest value and of the multiplier times the average of the last days."""
    s = series.dropna()
    return float(max(s.iloc[-1], multiplier * s.iloc[-averaging_days:].mean()))


def risk_measures(returns: pd.Series, window=250) -> pd.DataFrame:
    """Measures over 10 days that drive the two capital charges, by date.

    `es` is the 97.5% ES of the last twelve months and `stressed es` its maximum so far; `var` is
    the 99% VaR of one day scaled by the square root of ten, and `stressed var` its maximum so far.
    """
    es = rolling_var_es(returns, window, 0.025, horizon=10)["es"]
    var = np.sqrt(10) * rolling_var_es(returns, window, 0.01)["var"]
    measures = {"es": es, "stressed es": es.cummax(), "var": var, "stressed var": var.cummax()}
    return pd.DataFrame(measures)
