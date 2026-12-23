"""Out-of-sample forecasts of the yield curve and comparison of their accuracy.

Every forecast uses only the data known at its origin. The errors are actual less forecast yields,
in percent. The accuracy is compared with that of a random walk, the forecast of no change, by the
root mean squared error and by the test of Diebold and Mariano (1995) with the small-sample
correction of Harvey, Leybourne and Newbold (1997).
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import stats

from .nelson_siegel import (
    DIEBOLD_LI_LAMBDA,
    fit_dns_kalman,
    fit_ns_cross_section,
    fit_var1,
    kalman_filter,
    ns_loadings,
)

# --------------------------------------------------------------------------- forecasts


def _direct_forecast(factors: np.ndarray, horizon: int) -> np.ndarray:
    """Factors expected after `horizon` months, from the regression of each on its value then."""
    out = np.empty(factors.shape[1])
    for j, f in enumerate(factors.T):
        Z = np.column_stack([np.ones(len(f) - horizon), f[:-horizon]])
        constant, slope = np.linalg.lstsq(Z, f[horizon:], rcond=None)[0]
        out[j] = constant + slope * f[-1]
    return out


def _iterated_forecast(factors: np.ndarray, horizon: int) -> np.ndarray:
    """Factors expected after `horizon` months, from a VAR(1) iterated every month."""
    var, x = fit_var1(factors), factors[-1]
    for _ in range(horizon):
        x = var["c"] + var["A"] @ x
    return x


def recursive_forecasts(
    yields: pd.DataFrame,
    first_origin,
    horizons=(1, 6, 12),
    lam: float = DIEBOLD_LI_LAMBDA,
    min_obs: int = 60,
) -> dict:
    """Forecast errors by horizon and model, with an expanding estimation window.

    The models are the random walk and the two-step Nelson-Siegel model with two forecasts of the
    factors: a direct AR(1) regression of each one at the horizon, and an iterated VAR(1).
    """
    Y, dates = yields.to_numpy(dtype=float), yields.index
    L = ns_loadings(yields.columns.to_numpy(dtype=float), lam)
    factors = fit_ns_cross_section(yields, lam).to_numpy()  # each cross-section uses its date only
    start = max(int(np.searchsorted(dates, pd.Timestamp(first_origin))), min_obs)
    out = {}
    for h in horizons:
        origins = range(start, len(dates) - h)
        forecasts = {
            "random walk": [Y[t] for t in origins],
            "DNS AR(1), direct": [L @ _direct_forecast(factors[: t + 1], h) for t in origins],
            "DNS VAR(1)": [L @ _iterated_forecast(factors[: t + 1], h) for t in origins],
        }
        actual = yields.iloc[start + h :]
        out[h] = {name: actual - np.array(values) for name, values in forecasts.items()}
    return out


def recursive_kalman_forecasts(
    yields: pd.DataFrame,
    first_origin,
    horizons=(1, 6, 12),
    refit_every: int = 12,
    min_obs: int = 60,
    lam0: float = DIEBOLD_LI_LAMBDA,
    common_h: bool = False,
) -> dict:
    """Forecast errors of the state-space model by horizon, and the table of its `fits`.

    The parameters are estimated again every `refit_every` months on the data up to the origin;
    between two estimations the state is filtered with the latest parameters, again on the data up
    to the origin.
    """
    Y, dates = yields.to_numpy(dtype=float), yields.index
    start = max(int(np.searchsorted(dates, pd.Timestamp(first_origin))), min_obs)
    forecasts, fits, model = {h: [] for h in horizons}, {}, None
    for t in range(start, len(dates) - min(horizons)):
        if (t - start) % refit_every == 0:
            decay = lam0 if model is None else model.lam
            model = fit_dns_kalman(yields.iloc[: t + 1], lam0=decay, common_h=common_h)
            fits[dates[t]] = {
                "lambda": model.lam,
                "loglik": model.loglik,
                "converged": model.converged,
            }
        state = kalman_filter(model, Y[: t + 1])["filtered"][-1]
        for h in horizons:
            if t + h < len(dates):
                forecasts[h].append(model.forecast(state, h))
    out = {h: yields.iloc[start + h :] - np.array(values) for h, values in forecasts.items()}
    out["fits"] = pd.DataFrame(fits).T.rename_axis("origin").infer_objects()
    return out


def compare_models(yields: pd.DataFrame, first_origin, horizons=(1, 6, 12), **options) -> tuple:
    """Forecast errors by horizon and model, with the state-space model, and its estimates.

    The `options` are those of `recursive_kalman_forecasts`.
    """
    errors = recursive_forecasts(yields, first_origin, horizons)
    kalman = recursive_kalman_forecasts(yields, first_origin, horizons, **options)
    for h in horizons:
        errors[h]["DNS state space"] = kalman[h]
    return errors, kalman["fits"]


# --------------------------------------------------------------------------- accuracy


def rmse(errors: pd.DataFrame) -> pd.Series:
    """Root mean squared error by maturity, in the unit of the errors."""
    return np.sqrt((errors**2).mean())


def relative_rmse(errors: dict, periods: dict) -> pd.DataFrame:
    """RMSE of each model over that of the random walk, by period, horizon and maturity.

    `errors` maps horizons and models to forecast errors, `periods` names to a first and a last
    date.
    """
    rows = {}
    for period, (first, last) in periods.items():
        for horizon, models in errors.items():
            unchanged = rmse(models["random walk"].loc[first:last])
            for name, table in models.items():
                if name != "random walk":
                    rows[period, horizon, name] = rmse(table.loc[first:last]) / unchanged
    return pd.DataFrame(rows).T.rename_axis(["period", "horizon", "model"])


def diebold_mariano(e1, e2, horizon: int = 1, power: int = 2) -> dict:
    """Test of equal accuracy of two forecasts, with loss |error|^power.

    A negative statistic favours the first forecast. Without any difference in the losses the
    statistic and its p-value are missing.
    """
    e1, e2 = np.asarray(e1, dtype=float), np.asarray(e2, dtype=float)
    d = np.abs(e1) ** power - np.abs(e2) ** power
    n, mean = d.size, d.mean()
    centred = d - mean
    autocovariances = [centred[k:] @ centred[: n - k] / n for k in range(horizon)]
    variance = (autocovariances[0] + 2 * sum(autocovariances[1:])) / n
    if variance <= 0:
        return {"statistic": math.nan, "p_value": math.nan, "mean_loss_difference": mean}
    correction = math.sqrt((n + 1 - 2 * horizon + horizon * (horizon - 1) / n) / n)
    statistic = correction * mean / math.sqrt(variance)
    p_value = 2 * stats.t.sf(abs(statistic), n - 1)
    return {"statistic": statistic, "p_value": p_value, "mean_loss_difference": mean}


def diebold_mariano_table(errors: dict, maturities) -> pd.DataFrame:
    """Statistics of the models against the random walk, with one star at 5% and two at 1%.

    `errors` maps horizons and models to forecast errors; there is a column for each maturity.
    """
    rows = {}
    for horizon, models in errors.items():
        unchanged = models["random walk"]
        for name, table in models.items():
            if name == "random walk":
                continue
            tests = {m: diebold_mariano(table[m], unchanged[m], horizon) for m in maturities}
            rows[horizon, name] = {
                m: f"{test['statistic']:+.2f}"
                + "*" * sum(test["p_value"] < p for p in (0.05, 0.01))
                for m, test in tests.items()
            }
    return pd.DataFrame(rows).T.rename_axis(["horizon (months)", "model vs random walk"])
