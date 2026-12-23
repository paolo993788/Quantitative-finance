"""Tests of VaR and ES forecasts against the realised losses.

An exception, or hit, is a day on which the loss exceeds the VaR forecast on the day before.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

EXPECTED_EXCEPTIONS = 2.5  # 1% of the 250 days of the Basel test


def kupiec_pof(hits, alpha):
    """Kupiec (1995) proportion-of-failures likelihood-ratio test."""
    hits = np.asarray(hits, dtype=bool)
    n, x = hits.size, int(hits.sum())
    pi_hat = x / n
    log_l0 = (n - x) * np.log1p(-alpha) + x * np.log(alpha)
    log_l1 = (n - x) * np.log1p(-pi_hat) + x * np.log(pi_hat) if 0 < x < n else 0.0
    lr = -2.0 * (log_l0 - log_l1)
    counts = {"exceptions": x, "expected": alpha * n, "rate": pi_hat}
    return {**counts, "lr": lr, "p_value": stats.chi2.sf(lr, 1)}


def christoffersen_independence(hits):
    """Christoffersen (1998) test of independence of exceptions (first-order Markov)."""
    h = np.asarray(hits, dtype=int)
    prev, curr = h[:-1], h[1:]
    n00, n01, n10, n11 = (np.sum((prev == a) & (curr == b)) for a in (0, 1) for b in (0, 1))

    def xlogy(x, y):
        return x * np.log(y) if x > 0 else 0.0

    pi0 = n01 / (n00 + n01) if n00 + n01 > 0 else 0.0
    pi1 = n11 / (n10 + n11) if n10 + n11 > 0 else 0.0
    pi = (n01 + n11) / (n00 + n01 + n10 + n11)
    log_l0 = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    log_l1 = xlogy(n00, 1 - pi0) + xlogy(n01, pi0) + xlogy(n10, 1 - pi1) + xlogy(n11, pi1)
    lr = -2.0 * (log_l0 - log_l1)
    return {"pi01": pi0, "pi11": pi1, "lr": lr, "p_value": stats.chi2.sf(lr, 1)}


def conditional_coverage(hits, alpha):
    """Christoffersen (1998) joint test of coverage and independence (2 d.o.f.)."""
    pof = kupiec_pof(hits, alpha)
    ind = christoffersen_independence(hits)
    lr = pof["lr"] + ind["lr"]
    return {"lr": lr, "p_value": stats.chi2.sf(lr, 2)}


def basel_traffic_light(exceptions_250: int) -> str:
    """Basel Committee (1996) zones for 250 daily 99% VaR observations."""
    if exceptions_250 <= 4:
        return "green"
    if exceptions_250 <= 9:
        return "yellow"
    return "red"


def acerbi_szekely_z2(losses, var, es, alpha):
    """Acerbi and Szekely (2014) Z2 statistic for Expected Shortfall.

    Z2 = sum_t L_t 1{L_t > VaR_t} / (T alpha ES_t) - 1. Its expectation is 0
    when ES is correctly forecast; positive values signal underestimated
    risk. The authors report approximate 5% and 0.01% critical values of 0.70
    and 1.80 that hold across a wide range of distributions.
    """
    losses, var, es = (np.asarray(x, dtype=float) for x in (losses, var, es))
    hits = losses > var
    return float(np.sum(losses * hits / es) / (losses.size * alpha) - 1.0)


def backtest_table(returns: pd.Series, forecasts: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Exceptions and tests of the VaR of several models, the columns of `forecasts`."""
    rows = {}
    for name, var in forecasts.items():
        known = pd.DataFrame({"loss": -returns, "var": var}).dropna()
        hits = known["loss"] > known["var"]
        coverage = kupiec_pof(hits, alpha)
        rows[name] = {
            "observations": len(hits),
            "exceptions": coverage["exceptions"],
            "expected": coverage["expected"],
            "exception rate": coverage["rate"],
            "Kupiec p": coverage["p_value"],
            "independence p": christoffersen_independence(hits)["p_value"],
            "cond. coverage p": conditional_coverage(hits, alpha)["p_value"],
        }
    return pd.DataFrame(rows).T


def exceptions_by_year(returns: pd.Series, forecasts: pd.DataFrame) -> pd.DataFrame:
    """Number of exceptions of each model in each calendar year."""
    hits = forecasts.lt(-returns.reindex(forecasts.index), axis=0).astype(int)
    return hits.groupby(hits.index.year).sum()
