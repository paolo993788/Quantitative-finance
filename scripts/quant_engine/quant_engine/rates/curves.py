"""Zero curves of the euro area and the components of their movements.

The ECB estimates its euro area yield curves with the Svensson (1994) model and publishes every day
the parameters BETA0-BETA3, in percent, and TAU1 and TAU2, in years. The spot rates are continuously
compounded. A `SvenssonCurve` returns decimals, `zero_curves` percent; maturities are in years.
"""

from __future__ import annotations

from dataclasses import astuple, dataclass

import numpy as np
import pandas as pd

from ..data import SVENSSON_COLUMNS

# --------------------------------------------------------------------------- Svensson curves


def svensson_zero_rates(maturity, beta0, beta1, beta2, beta3, tau1, tau2):
    """Spot rates (decimals) from the formula of the model, with broadcasting."""
    maturity = np.maximum(np.asarray(maturity, dtype=float), 1e-10)
    x1, x2 = maturity / tau1, maturity / tau2
    exp1, exp2 = np.exp(-x1), np.exp(-x2)
    f1 = (1.0 - exp1) / x1
    f2 = f1 - exp1
    f3 = (1.0 - exp2) / x2 - exp2
    return (beta0 + beta1 * f1 + beta2 * f2 + beta3 * f3) / 100.0


@dataclass(frozen=True)
class SvenssonCurve:
    """The curve of one day; the betas are in percent, the taus in years."""

    beta0: float
    beta1: float
    beta2: float
    beta3: float
    tau1: float
    tau2: float

    @classmethod
    def from_series(cls, row) -> SvenssonCurve:
        """Curve of a row of `data.svensson_parameters`."""
        return cls(*(float(row[name]) for name in SVENSSON_COLUMNS))

    def zero_rate(self, maturity):
        """Continuously compounded spot rate (decimal) for maturities in years."""
        return svensson_zero_rates(maturity, *astuple(self))

    def forward_rate(self, maturity):
        """Instantaneous forward rate (decimal, continuous compounding)."""
        m = np.asarray(maturity, dtype=float)
        x1, x2 = m / self.tau1, m / self.tau2
        first = self.beta1 * np.exp(-x1) + self.beta2 * x1 * np.exp(-x1)
        return (self.beta0 + first + self.beta3 * x2 * np.exp(-x2)) / 100.0

    def discount(self, maturity):
        """Discount factor."""
        m = np.asarray(maturity, dtype=float)
        return np.exp(-self.zero_rate(m) * m)


def zero_curves(svensson: pd.DataFrame, maturities, freq: str | None = "ME") -> pd.DataFrame:
    """Zero rates in percent, dates x maturities, from Svensson parameters.

    With `freq` the parameters are first sampled at the last available day of each period.
    """
    params = svensson.resample(freq).last().dropna() if freq else svensson.dropna()
    maturities = np.asarray(maturities, dtype=float)
    rows = [
        100.0 * SvenssonCurve.from_series(row).zero_rate(maturities) for _, row in params.iterrows()
    ]
    return pd.DataFrame(rows, index=params.index, columns=maturities)


# --------------------------------------------------------------------------- principal components


def principal_components(changes: pd.DataFrame, n: int = 3) -> dict:
    """Principal components of the changes in the yields (Litterman and Scheinkman, 1991).

    The signs are fixed: the loadings of the level are positive on average, those of the slope rise
    with the maturity and those of the curvature are positive at the middle one. Returns `loadings`,
    share of the variance `explained`, `scores` and `eigenvalues` of the covariance matrix.
    """
    X = changes.dropna().to_numpy(dtype=float)
    X = X - X.mean(axis=0)
    cov = np.cov(X, rowvar=False)
    values, vectors = np.linalg.eigh(cov)
    values, vectors = values[::-1], vectors[:, ::-1]  # from the largest eigenvalue
    if vectors[:, 0].mean() < 0:
        vectors[:, 0] *= -1
    if n > 1 and vectors[-1, 1] - vectors[0, 1] < 0:
        vectors[:, 1] *= -1
    if n > 2 and vectors[vectors.shape[0] // 2, 2] < 0:
        vectors[:, 2] *= -1
    names = ["level", "slope", "curvature"] + [f"PC{i + 1}" for i in range(3, vectors.shape[1])]
    loadings = pd.DataFrame(vectors[:, :n], index=changes.columns, columns=names[:n])
    explained = pd.Series(
        values / values.sum(), index=names[: len(values)], name="share of variance"
    )
    scores = pd.DataFrame(X @ vectors[:, :n], index=changes.dropna().index, columns=names[:n])
    return {"loadings": loadings, "explained": explained, "scores": scores, "eigenvalues": values}
