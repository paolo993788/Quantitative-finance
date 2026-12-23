"""Dynamic Nelson-Siegel model of the yield curve (Diebold and Li, 2006).

Every curve is described by three factors, level, slope and curvature, with loadings that depend on
the maturity through a decay `lam`. The factors follow a VAR(1). There are two ways to estimate the
model:

- in two steps: the factors by OLS at each date with a fixed decay, then their dynamics;
- in one step, as a state-space model, by maximum likelihood with the Kalman filter (Diebold,
  Rudebusch and Aruoba, 2006).

Yields are in percent and maturities in years; the decay is per year.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd
from scipy import optimize

from .. import require_cpp

DIEBOLD_LI_LAMBDA = 0.0609 * 12  # the loading of the curvature peaks at 30 months (Diebold and Li)
MIN_H = 1e-4  # lowest standard deviation of the measurement errors in the estimation: 0.01 bp
FACTORS = ["level", "slope", "curvature"]

# --------------------------------------------------------------------------- two-step estimation


def ns_loadings(maturities, lam: float = DIEBOLD_LI_LAMBDA) -> np.ndarray:
    """Loadings of level, slope and curvature, one row for each maturity."""
    tau = np.maximum(np.asarray(maturities, dtype=float), 1e-10)
    x = lam * tau
    slope = -np.expm1(-x) / x  # (1 - e^{-x}) / x without cancellation for small x
    return np.column_stack([np.ones_like(tau), slope, slope - np.exp(-x)])


def fit_ns_cross_section(yields: pd.DataFrame, lam: float = DIEBOLD_LI_LAMBDA) -> pd.DataFrame:
    """Level, slope and curvature at each date, by OLS with a fixed decay."""
    X = ns_loadings(yields.columns.to_numpy(dtype=float), lam)
    beta = np.linalg.lstsq(X, yields.to_numpy(dtype=float).T, rcond=None)[0].T
    return pd.DataFrame(beta, index=yields.index, columns=FACTORS)


def fit_var1(factors) -> dict:
    """VAR(1) x_t = c + A x_{t-1} + e_t by OLS: `c`, `A`, `Sigma` of the residuals and `mean`."""
    F = np.asarray(factors, dtype=float)
    Z = np.column_stack([np.ones(F.shape[0] - 1), F[:-1]])
    B = np.linalg.lstsq(Z, F[1:], rcond=None)[0]
    resid = F[1:] - Z @ B
    c, A = B[0], B[1:].T
    k = F.shape[1]
    Sigma = resid.T @ resid / (resid.shape[0] - k - 1)
    stable = np.all(np.abs(np.linalg.eigvals(A)) < 1)
    mean = np.linalg.solve(np.eye(k) - A, c) if stable else F.mean(axis=0)
    return {"c": c, "A": A, "Sigma": Sigma, "mean": mean}


# --------------------------------------------------------------------------- state-space model


@dataclass
class DNSModel:
    """State-space form of the model.

        y_t = L(lam) f_t + e_t,                e_t ~ N(0, diag(h^2))
        f_t - mu = A (f_{t-1} - mu) + u_t,     u_t ~ N(0, Q)

    With `common_h` the standard deviation of the measurement errors is the same at every maturity.
    """

    lam: float
    mu: np.ndarray
    A: np.ndarray
    Q: np.ndarray
    h: np.ndarray  # standard deviations of the measurement errors, percent
    maturities: np.ndarray
    loglik: float = float("nan")
    converged: bool = False
    common_h: bool = False

    def pack(self) -> np.ndarray:
        """Parameters without constraints.

        They are the logarithms of `lam` and `h`, `mu`, `A` and the Cholesky factor of `Q`.
        """
        C = np.linalg.cholesky(self.Q)
        tril = np.tril_indices(3)
        chol = C[tril].copy()
        chol[[0, 2, 5]] = np.log(np.diag(C))
        log_h = [math.log(float(np.mean(self.h)))] if self.common_h else np.log(self.h)
        return np.concatenate([[math.log(self.lam)], self.mu, self.A.ravel(), chol, log_h])

    @classmethod
    def unpack(cls, theta, maturities) -> DNSModel:
        """Inverse of `pack`; a vector with a single log h means a common measurement error."""
        theta = np.asarray(theta, dtype=float)
        n = len(maturities)
        lam = math.exp(theta[0])
        mu, A = theta[1:4], theta[4:13].reshape(3, 3)
        chol = theta[13:19].copy()
        chol[[0, 2, 5]] = np.exp(chol[[0, 2, 5]])
        C = np.zeros((3, 3))
        C[np.tril_indices(3)] = chol
        common = theta.size == 20 and n > 1
        h = np.full(n, math.exp(theta[19])) if common else np.exp(theta[19 : 19 + n])
        return cls(lam, mu, A, C @ C.T, h, np.asarray(maturities, dtype=float), common_h=common)

    def forecast(self, state, horizon: int) -> np.ndarray:
        """Yields expected `horizon` months after a filtered state, percent."""
        x = np.asarray(state, dtype=float)
        for _ in range(horizon):
            x = self.mu + self.A @ (x - self.mu)
        return ns_loadings(self.maturities, self.lam) @ x


def _is_stationary(A: np.ndarray) -> bool:
    return bool(np.all(np.abs(np.linalg.eigvals(A)) < 0.999))


def _initial_state_covariance(A: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """Unconditional covariance of the factors, or a diffuse prior if they are not stationary."""
    if _is_stationary(A):
        P = np.linalg.solve(np.eye(9) - np.kron(A, A), Q.ravel()).reshape(3, 3)
        return 0.5 * (P + P.T)
    return np.eye(3) * 1e4


def _engine_arguments(model: DNSModel, yields) -> tuple:
    """Data, parameters and initial covariance in the order of the C++ functions."""
    P0 = _initial_state_covariance(model.A, model.Q)
    parameters = (model.lam, model.mu, model.A, model.Q, model.h)
    return (np.asarray(yields, dtype=float), model.maturities, *parameters, P0)


def kalman_filter(model: DNSModel, yields, keep_states: bool = True) -> dict:
    """Kalman filter of the model in C++, with 3 x 3 factorisations only (Woodbury update).

    The state starts from its unconditional distribution, or from a diffuse prior if the factors are
    not stationary. Missing values are skipped. Returns `loglik` and, with `keep_states`, the
    `filtered` and the `predicted` factors.
    """
    out = require_cpp().dns_kalman_filter(
        *_engine_arguments(model, yields), keep_states=keep_states
    )
    out["loglik"] = float(out["loglik"])
    return out


def kalman_filter_reference(model: DNSModel, yields) -> dict:
    """The filter of `kalman_filter` in NumPy, with the textbook update."""
    Y = np.asarray(yields, dtype=float)
    T = len(Y)
    L = ns_loadings(model.maturities, model.lam)
    A, Q, mu = model.A, model.Q, model.mu
    H = np.diag(model.h**2)
    x, P = mu.copy(), _initial_state_covariance(A, Q)
    filtered = np.zeros((T, 3))
    predicted = np.zeros((T, 3))
    loglik = 0.0
    for t in range(T):
        if t > 0:
            x = mu + A @ (x - mu)
            P = A @ P @ A.T + Q
        predicted[t] = x
        ok = np.isfinite(Y[t])
        if ok.any():
            Lt = L[ok]
            v = Y[t, ok] - Lt @ x
            S = Lt @ P @ Lt.T + H[np.ix_(ok, ok)]
            try:
                cho = np.linalg.cholesky(S)
            except np.linalg.LinAlgError:
                return {"loglik": -np.inf, "filtered": filtered, "predicted": predicted}
            w = np.linalg.solve(cho, v)
            log_det = 2 * np.log(np.diag(cho)).sum()
            loglik -= 0.5 * (ok.sum() * math.log(2 * math.pi) + log_det + w @ w)
            K = P @ Lt.T @ np.linalg.inv(S)
            x = x + K @ v
            P = (np.eye(3) - K @ Lt) @ P
            P = 0.5 * (P + P.T)
        filtered[t] = x
    return {"loglik": float(loglik), "filtered": filtered, "predicted": predicted}


# --------------------------------------------------------------------------- maximum likelihood


def loglik_gradient(model: DNSModel, yields) -> tuple[float, np.ndarray]:
    """Log-likelihood and its gradient with respect to the parameters of `DNSModel.pack`.

    The C++ engine returns the exact score of the state-space parameters (Fisher's identity with the
    smoothed factors, Koopman and Shephard, 1992). The chain rule adds the initial covariance P0 = A
    P0 A' + Q, through the adjoint equation W = A' W A + dl/dP0, and the packing (logarithms and the
    Cholesky factor of Q).
    """
    arguments = _engine_arguments(model, yields)
    A, P0 = model.A, arguments[-1]
    score = require_cpp().dns_score(*arguments)
    if not np.isfinite(score["loglik"]):
        return -np.inf, np.zeros(19 + (1 if model.common_h else model.h.size))
    W = np.zeros((3, 3))
    if _is_stationary(A):
        W = np.linalg.solve(np.eye(9) - np.kron(A, A).T, score["P0"].ravel()).reshape(3, 3)
    C = np.linalg.cholesky(model.Q)
    d_chol = 2.0 * (score["Q"] + W) @ C
    d_chol[np.diag_indices(3)] *= np.diag(C)
    d_A = score["A"] + 2.0 * W @ A @ P0
    d_log_h = [score["log_h"].sum()] if model.common_h else score["log_h"]
    parts = (
        [model.lam * score["lam"]],
        score["mu"],
        d_A.ravel(),
        d_chol[np.tril_indices(3)],
        d_log_h,
    )
    return float(score["loglik"]), np.concatenate(parts)


def _hessian(gradient, theta, step: float = 1e-5) -> np.ndarray:
    """Hessian from central differences of an exact gradient, symmetrised."""
    shifts = step * np.eye(theta.size)
    H = np.array([(gradient(theta + e) - gradient(theta - e)) / (2 * step) for e in shifts])
    return 0.5 * (H + H.T)


def _maximise_likelihood(
    start: DNSModel, Y: np.ndarray, max_rounds: int, tol: float, grad_tol: float
) -> DNSModel:
    """Local maximum of the likelihood from one starting point: BFGS, then Newton steps."""

    def packed(z):
        """Parameters with a smooth floor on the measurement errors: h^2 = MIN_H^2 + exp(2 z)."""
        h = 0.5 * np.log(MIN_H**2 + np.exp(2 * np.minimum(z[19:], 50.0)))
        return np.concatenate([z[:19], h])

    def objective(z):
        """Negative log-likelihood and its gradient."""
        theta, rejected = packed(z), (1e12, np.zeros(z.size))
        model = DNSModel.unpack(theta, start.maturities)
        if not (np.all(np.isfinite(model.A)) and 0.02 < model.lam < 5.0):
            return rejected
        if np.max(np.abs(np.linalg.eigvals(model.A))) >= 1.0:
            return rejected
        loglik, gradient = loglik_gradient(model, Y)
        gradient[19:] *= np.exp(2 * (z[19:] - theta[19:]))
        return (-loglik, -gradient) if np.isfinite(loglik) else rejected

    z = start.pack()
    best = objective(z)[0]
    for _ in range(max_rounds):
        options = {"gtol": 1e-6, "maxiter": 5000}
        res = optimize.minimize(objective, z, jac=True, method="BFGS", options=options)
        improvement = best - res.fun
        if res.fun <= best:
            z, best = res.x, res.fun
        if improvement < tol:
            break
    gradient = objective(z)[1]
    for _ in range(max_rounds):
        if np.max(np.abs(gradient)) < 1e-3 * grad_tol:
            break
        H = _hessian(lambda x: objective(x)[1], z)
        try:
            np.linalg.cholesky(H)
        except np.linalg.LinAlgError:
            break  # not a proper interior optimum, e.g. a degenerate fit with free variances
        direction = -np.linalg.solve(H, gradient)
        for t in 0.5 ** np.arange(12):
            value, trial = objective(z + t * direction)
            # Rounding hides the last improvements of the likelihood: there the gradient decides.
            as_good = value <= best + 1e-10 * (1.0 + abs(best))
            if as_good and np.max(np.abs(trial)) < np.max(np.abs(gradient)):
                z, best, gradient = z + t * direction, value, trial
                break
        else:
            break
    model = DNSModel.unpack(packed(z), start.maturities)
    model.loglik, gradient = loglik_gradient(model, Y)
    model.converged = bool(np.max(np.abs(gradient)) < grad_tol)
    return model


def fit_dns_kalman(
    yields: pd.DataFrame,
    lam0: float = DIEBOLD_LI_LAMBDA,
    common_h: bool = False,
    max_rounds: int = 10,
    tol: float = 1e-6,
    grad_tol: float = 1e-2,
) -> DNSModel:
    """Maximum-likelihood estimate of the state-space model, started from the two-step one.

    BFGS with the exact gradient (`loglik_gradient`) is restarted from its own solution until the
    log-likelihood improves by less than `tol`. Newton steps with a halving line search then finish
    the polish while the Hessian is positive definite: near the optimum BFGS stalls once the changes
    of the likelihood are at rounding level, whereas Newton steps only use the gradient. `converged`
    reports whether the largest component of the gradient with respect to the packed parameters is
    below `grad_tol`.

    Non-stationary factor dynamics and decays outside (0.02, 5) per year are excluded, and the
    measurement standard deviations stay above `MIN_H`. With `common_h` one measurement variance is
    shared by all maturities, which rules out the degenerate optima where some maturities are
    observed without error. Those optima are many, one for each choice of the maturities: with free
    variances the estimation therefore also starts from the optimum of the common-variance model,
    with equal variances and with those of its fitting errors, and the best optimum is kept.
    """
    maturities = yields.columns.to_numpy(dtype=float)
    Y = yields.to_numpy(dtype=float)
    factors = fit_ns_cross_section(yields, lam0)
    var = fit_var1(factors.to_numpy())
    errors = Y - factors.to_numpy() @ ns_loadings(maturities, lam0).T
    h = np.maximum(np.nanstd(errors, axis=0), 1e-3)
    if common_h:
        h = np.full(maturities.size, math.sqrt(np.mean(h**2)))
    mu, Q = factors.mean().to_numpy(), var["Sigma"] + 1e-8 * np.eye(3)
    starts = [DNSModel(lam0, mu, var["A"], Q, h, maturities, common_h=common_h)]
    if not common_h:
        common = fit_dns_kalman(yields, lam0, True, max_rounds, tol, grad_tol)
        common = replace(common, common_h=False)
        errors = Y - kalman_filter(common, Y)["filtered"] @ ns_loadings(maturities, common.lam).T
        starts += [common, replace(common, h=np.maximum(np.nanstd(errors, axis=0), 1e-3))]
    fits = [_maximise_likelihood(start, Y, max_rounds, tol, grad_tol) for start in starts]
    return max(fits, key=lambda model: model.loglik)


def parameter_names(maturities, common_h: bool = False) -> list[str]:
    """Names of the parameters of `DNSModel.pack`."""
    mu = [f"mu {a}" for a in FACTORS]
    A = [f"A {a}<-{b}" for a in FACTORS for b in FACTORS]
    Q = [f"chol Q {i}{j}" for i, j in zip(*np.tril_indices(3))]
    h = ["log h"] if common_h else [f"log h {m:g}y" for m in maturities]
    return ["log lambda", *mu, *A, *Q, *h]


def dns_standard_errors(model: DNSModel, yields) -> pd.Series:
    """Asymptotic standard errors of the parameters of `DNSModel.pack`.

    They come from the inverse of the Hessian of the log-likelihood, by central differences of the
    exact gradient. The standard error of lambda itself is lambda times that of its logarithm.
    """
    Y = np.asarray(yields, dtype=float)

    def gradient(theta):
        return loglik_gradient(DNSModel.unpack(theta, model.maturities), Y)[1]

    variance = np.diag(np.linalg.pinv(-_hessian(gradient, model.pack())))
    names = parameter_names(model.maturities, model.common_h)
    se = np.sqrt(np.where(variance > 0, variance, np.nan))
    return pd.Series(se, index=names, name="standard error")
