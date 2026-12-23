"""Zero curves of the ECB and the components of their movements."""

import numpy as np
import pandas as pd
import pytest
from scipy import integrate

from quant_engine.data import SVENSSON_COLUMNS, synthetic
from quant_engine.rates import curves
from quant_engine.rates.nelson_siegel import ns_loadings

MATURITIES = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])


def test_svensson_limits_and_forward_consistency():
    curve = curves.SvenssonCurve(2.1, 1.6, -2.5, 3.0, 1.2, 9.5)
    assert curve.zero_rate(1e-8) == pytest.approx((2.1 + 1.6) / 100, abs=1e-8)
    assert curve.zero_rate(1e4) == pytest.approx(2.1 / 100, abs=1e-4)
    for m in (0.5, 5.0, 30.0):
        avg_forward, _ = integrate.quad(curve.forward_rate, 0, m, epsabs=1e-14)
        assert curve.zero_rate(m) == pytest.approx(avg_forward / m, abs=1e-12)
    assert curve.discount(10.0) == pytest.approx(np.exp(-10 * curve.zero_rate(10.0)))


def test_zero_curves_use_the_last_day_of_each_month():
    parameters = synthetic.svensson_parameters("2024-01-01", "2024-03-29")
    table = curves.zero_curves(parameters, [1.0, 10.0])
    assert list(table.index.strftime("%Y-%m-%d")) == ["2024-01-31", "2024-02-29", "2024-03-31"]
    for month, day in (("2024-01-31", "2024-01-31"), ("2024-03-31", "2024-03-29")):
        curve = curves.SvenssonCurve.from_series(parameters.loc[day])
        np.testing.assert_allclose(table.loc[month], 100 * curve.zero_rate([1.0, 10.0]))
    every_day = curves.svensson_zero_rates(10.0, *parameters[SVENSSON_COLUMNS].to_numpy().T)
    np.testing.assert_allclose(curves.zero_curves(parameters, [10.0], None)[10.0], 100 * every_day)


def test_principal_components_are_orthonormal_with_sign_conventions():
    rng = np.random.default_rng(2)
    factors = 0.5 + rng.standard_normal((300, 3)) * [0.3, 0.15, 0.08]
    errors = 0.01 * rng.standard_normal((300, MATURITIES.size))
    changes = pd.DataFrame(factors @ ns_loadings(MATURITIES).T + errors, columns=MATURITIES)
    pca = curves.principal_components(changes)
    V = pca["loadings"].to_numpy()
    np.testing.assert_allclose(V.T @ V, np.eye(3), atol=1e-12)
    assert pca["explained"].sum() == pytest.approx(1.0)
    assert pca["explained"].iloc[:3].sum() > 0.99
    np.testing.assert_allclose(pca["scores"].mean(), 0.0, atol=1e-12)
    np.testing.assert_allclose(pca["scores"].cov(), np.diag(pca["eigenvalues"][:3]), atol=1e-12)
    assert V[:, 0].mean() > 0 and V[-1, 1] > V[0, 1] and V[MATURITIES.size // 2, 2] > 0
