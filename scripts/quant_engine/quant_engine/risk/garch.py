"""GARCH(1,1) and GJR-GARCH(1,1) estimation and forecasting.

The C++ engine performs maximum-likelihood estimation (BFGS with the exact
gradient, Nelder-Mead as a check) and the rolling out-of-sample forecasts.
Constraints: omega, alpha, beta and alpha + gamma > 0 (gamma may be negative)
and alpha + gamma / 2 + beta < 1. This module adds a pure Python reference
likelihood, a SciPy-based reference estimator, standard errors and the news
impact curve. Returns are expected in percent (100 x log-returns), which keeps
the optimisation well scaled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize, special

from .. import require_cpp

PARAM_NAMES = ("mu", "omega", "alpha", "gamma", "beta", "nu")  # in the order of the C++ engine


def _free_names(model: str, dist: str) -> list:
    """Parameters estimated by a model with a distribution of the shocks."""
    names = ["mu", "omega", "alpha", "beta"]
    if model == "gjr":
        names.insert(3, "gamma")
    if dist == "t":
        names.append("nu")
    return names


def _values(params: dict) -> list:
    """Parameters in the order of the C++ engine, zero where the model has none."""
    return [params.get(name, 0.0) for name in PARAM_NAMES]


@dataclass
class GarchResult:
    """Estimates of a model ("garch" or "gjr") with "normal" or "t" shocks."""

    model: str
    dist: str
    params: dict
    std_errors: dict
    loglik: float
    n_obs: int
    converged: bool

    @property
    def n_params(self) -> int:
        """Number of estimated parameters."""
        return len(_free_names(self.model, self.dist))

    @property
    def aic(self) -> float:
        """Akaike information criterion."""
        return -2.0 * self.loglik + 2.0 * self.n_params

    @property
    def bic(self) -> float:
        """Bayesian information criterion."""
        return -2.0 * self.loglik + self.n_params * math.log(self.n_obs)

    @property
    def persistence(self) -> float:
        """Share of the excess variance that is left after one step."""
        p = self.params
        return p["alpha"] + 0.5 * p["gamma"] + p["beta"]

    @property
    def half_life(self) -> float:
        """Half-life of a volatility shock, in observations."""
        return math.log(0.5) / math.log(self.persistence)

    def summary(self) -> pd.DataFrame:
        """Estimates and standard errors."""
        names = _free_names(self.model, self.dist)
        columns = {
            "estimate": [self.params[name] for name in names],
            "std_error": [self.std_errors.get(name, np.nan) for name in names],
        }
        return pd.DataFrame(columns, index=names)


# --------------------------------------------------------------------------- likelihood


def nll(returns, params: dict, model="gjr", dist="t") -> float:
    """Negative log-likelihood from the C++ engine."""
    returns = np.asarray(returns, dtype=float)
    return require_cpp().garch_nll(returns, *_values(params), model, dist)[0]


def conditional_variance(returns, params: dict, model="gjr", dist="t") -> np.ndarray:
    """Conditional variance of every return and of the next one, which is a forecast."""
    returns = np.asarray(returns, dtype=float)
    return require_cpp().garch_nll(returns, *_values(params), model, dist)[1]


def nll_reference(returns, params: dict, model="gjr", dist="t"):
    """Pure Python negative log-likelihood (reference for the C++ version)."""
    r = np.asarray(returns, dtype=float)
    mu, omega, alpha = params["mu"], params["omega"], params["alpha"]
    gamma = params.get("gamma", 0.0) if model == "gjr" else 0.0
    beta, nu = params["beta"], params.get("nu", 0.0)
    e = r - mu
    s2 = float(np.mean(e**2))
    total = 0.0
    if dist == "t":
        const = special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2)
        const -= 0.5 * math.log(math.pi * (nu - 2))
    for et in e:
        if not s2 > 0.0:
            return 1e10  # infeasible trial point (the optimiser may step outside the constraints)
        if dist == "t":
            tail = 0.5 * (nu + 1) * math.log1p(et * et / ((nu - 2) * s2))
            total -= const - 0.5 * math.log(s2) - tail
        else:
            total += 0.5 * (math.log(2 * math.pi) + math.log(s2) + et * et / s2)
        s2 = omega + (alpha + (gamma if et < 0 else 0.0)) * et * et + beta * s2
    return total


# --------------------------------------------------------------------------- estimation


def _numerical_std_errors(returns, params: dict, model: str, dist: str) -> dict:
    """Classical standard errors, from a central-difference Hessian of the likelihood."""
    names = _free_names(model, dist)
    x0 = np.array([params[n] for n in names])
    h = np.maximum(np.abs(x0) * 1e-4, 1e-6)

    def f(x):
        return nll(returns, {**params, **dict(zip(names, x))}, model, dist)

    k, steps = len(x0), np.diag(h)
    H = np.empty((k, k))
    for i in range(k):
        for j in range(i, k):
            a, b = steps[i], steps[j]
            change = f(x0 + a + b) - f(x0 + a - b) - f(x0 - a + b) + f(x0 - a - b)
            H[i, j] = H[j, i] = change / (4 * h[i] * h[j])
    try:
        cov = np.linalg.inv(H)
        se = np.sqrt(np.where(np.diag(cov) > 0, np.diag(cov), np.nan))
    except np.linalg.LinAlgError:
        se = np.full(k, np.nan)
    return dict(zip(names, se))


def fit(returns, model="gjr", dist="t", std_errors=True, method="bfgs") -> GarchResult:
    """Maximum-likelihood estimates from the C++ engine.

    The method is BFGS with the exact gradient, from several starting points, or "nelder-mead",
    which is slower and can stop at a local optimum.
    """
    r = np.asarray(returns, dtype=float)
    res = require_cpp().garch_fit(r, model, dist, method)
    params = {n: res[n] for n in PARAM_NAMES}
    se = _numerical_std_errors(r, params, model, dist) if std_errors else {}
    return GarchResult(model, dist, params, se, -res["nll"], len(r), bool(res["converged"]))


def fit_reference(returns, model="gjr", dist="t") -> GarchResult:
    """Reference estimator: SciPy SLSQP on the pure Python likelihood."""
    r = np.asarray(returns, dtype=float)
    names = _free_names(model, dist)
    var = r.var()
    parameters = {  # starting value and bounds
        "mu": (r.mean(), (None, None)),
        "omega": (0.05 * var, (1e-8 * var, 10 * var)),
        "alpha": (0.05, (0.0, 1.0)),
        "gamma": (0.05, (-1.0, 1.0)),
        "beta": (0.9, (0.0, 1.0)),
        "nu": (8.0, (2.05, 500.0)),
    }
    start, bounds = zip(*(parameters[name] for name in names))

    def unpack(x):
        p = dict(zip(names, x))
        p.setdefault("gamma", 0.0)
        p.setdefault("nu", 0.0)
        return p

    def objective(x):
        return nll_reference(r, unpack(x), model, dist)

    def stationarity(x):
        p = unpack(x)
        return 1.0 - 1e-6 - (p["alpha"] + 0.5 * p["gamma"] + p["beta"])

    def positive_news_response(x):
        p = unpack(x)
        return p["alpha"] + p["gamma"]

    constraints = [{"type": "ineq", "fun": f} for f in (stationarity, positive_news_response)]
    options = {"ftol": 1e-12, "maxiter": 1000}
    sol = optimize.minimize(
        objective, start, method="SLSQP", bounds=bounds, constraints=constraints, options=options
    )
    params = unpack(sol.x)
    return GarchResult(model, dist, params, {}, -sol.fun, len(r), bool(sol.success))


# --------------------------------------------------------------------------- forecasts


def simulate(params: dict, n: int, seed: int, model="gjr", dist="t", burn=1000) -> np.ndarray:
    """Simulated returns, after `burn` discarded ones."""
    return require_cpp().garch_simulate(*_values(params), n, seed, model, dist, burn)


def news_impact_curve(result: GarchResult, shocks):
    """Variance of the next day as a function of the shock of today (Engle and Ng, 1993).

    The variance of today is at its unconditional level.
    """
    p = result.params
    gamma = p["gamma"] if result.model == "gjr" else 0.0
    uncond = p["omega"] / (1.0 - result.persistence)
    e = np.asarray(shocks, dtype=float)
    return p["omega"] + (p["alpha"] + gamma * (e < 0)) * e**2 + p["beta"] * uncond


def rolling_forecast(
    returns: pd.Series,
    window=1000,
    refit_every=20,
    model="gjr",
    dist="t",
    alphas=(0.01, 0.025),
    n_threads=0,
) -> pd.DataFrame:
    """Forecasts of the next day over a rolling window, computed in parallel by the C++ engine.

    The row of a date uses only the returns before it. Columns: `mu`, `sigma`, `nu` and, for each
    tail probability in `alphas`, the VaR and the ES of the filtered historical simulation.
    """
    values, alphas = returns.to_numpy(dtype=float), np.asarray(alphas, dtype=float)
    out = require_cpp().garch_rolling_forecast(
        values, window, refit_every, model, dist, alphas, n_threads
    )
    columns = {name: out[name] for name in ("mu", "sigma", "nu")}
    frame = pd.DataFrame(columns, index=returns.index[window:])
    for j, a in enumerate(alphas):
        frame[f"fhs_var_{a:g}"] = out["fhs_var"][:, j]
        frame[f"fhs_es_{a:g}"] = out["fhs_es"][:, j]
    frame.attrs["params"] = pd.DataFrame(out["params"], columns=PARAM_NAMES)
    frame.attrs["converged"] = np.asarray(out["converged"], dtype=bool)
    return frame
