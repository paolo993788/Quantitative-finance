"""The option desk of the case study: contract, volatility forecast and scale of the P&L."""

import math

import numpy as np
import pytest

from quant_engine.data import synthetic
from quant_engine.pricing import hedging, option_desk


@pytest.fixture(scope="module")
def desk():
    rates = synthetic.fx_rates(("USD",), "2015-01-01", "2025-12-31")["USD"]
    return option_desk.OptionDesk.from_history(rates, usd=0.04, eur=0.02, n_paths=20_000)


def test_contract_is_struck_at_the_forward(desk):
    assert desk.years == 0.5
    assert desk.strike == pytest.approx(desk.spot * math.exp(0.02 * 0.5), rel=1e-15)
    call = desk.price(0.08)["price"]  # at the forward: S e^{-q T} (2 N(sigma sqrt(T) / 2) - 1)
    expected = (
        desk.spot * math.exp(-0.02 * 0.5) * math.erf(0.08 * math.sqrt(0.5) / 2 / math.sqrt(2))
    )
    assert call == pytest.approx(expected, rel=1e-12)


def test_fair_volatility_averages_the_expected_variances(desk):
    p, variance = desk.fit.params, desk.next_variance
    path = []
    for _ in range(desk.days):  # the recursion of the expected variance of the GJR model
        path.append(variance)
        variance = p["omega"] + desk.fit.persistence * variance
    assert desk.fair_volatility == pytest.approx(math.sqrt(252 * np.mean(path)) / 100, rel=1e-10)
    assert variance == pytest.approx(desk.long_run_variance, rel=0.5)  # on its way to the mean


def test_heston_parameters_match_the_conditional_variances(desk):
    v0, kappa, theta, sigma, rho = desk.heston_parameters()
    annual = 252 * desk.variances / 1e4
    assert (v0, rho) == (pytest.approx(annual[-1]), 0.0)
    assert theta == pytest.approx(252 * desk.long_run_variance / 1e4)
    assert math.exp(-kappa * desk.fit.half_life / 252) == pytest.approx(0.5)
    assert sigma**2 * theta / (2 * kappa) == pytest.approx(annual.var())  # stationary variance


def test_profit_and_loss_of_the_whole_notional(desk):
    volatility = desk.fair_volatility
    contract = (desk.spot, desk.strike, desk.years, desk.rate_usd, desk.rate_eur)
    options = {"mu": 0.02, "sigma": volatility, "cost_rate": desk.cost_rate, "seed": desk.seed}
    one = hedging.simulate(*contract, volatility, volatility, n_paths=desk.n_paths, **options)
    run = desk.hedge("GBM")
    scale = desk.notional / desk.spot
    np.testing.assert_allclose(run["pnl"], scale * one["pnl"], rtol=1e-12)
    assert run["premium"] == pytest.approx(scale * desk.price(volatility)["price"])


def test_options_of_the_hedge_have_their_effect(desk):
    base, monthly = desk.hedge(), desk.hedge(rebalance_every=21)
    assert monthly["pnl"].std() > 2 * base["pnl"].std()
    assert monthly["costs"].mean() < base["costs"].mean()
    dearer = desk.hedge(volatility=desk.fair_volatility + 0.02)
    assert dearer["premium"] > base["premium"] and dearer["pnl"].mean() > base["pnl"].mean()
    stressed = desk.hedge(first_variance=10 * desk.next_variance)
    assert stressed["pnl"].std() > base["pnl"].std()
    stochastic = desk.hedge("Heston")["pnl"]
    assert stochastic.std() != base["pnl"].std() and abs(stochastic.mean()) < stochastic.std()


def test_interest_rates_and_their_replacement():
    rates = option_desk.interest_rates(synthetic, "2025-12-31", 0.5)
    assert rates["USD"] == pytest.approx(math.log(1.04))
    assert 0.0 < rates["EUR"] < 0.05

    class Unreachable:
        """A source that does not answer for one of the two rates."""

        svensson_parameters = staticmethod(synthetic.svensson_parameters)

        @staticmethod
        def treasury_bill_rate(end):
            raise OSError("no connection")

    with pytest.warns(RuntimeWarning, match="USD rate not available"):
        partial = option_desk.interest_rates(Unreachable, "2025-12-31", 0.5)
    assert partial == {"USD": option_desk.ASSUMED_RATES["USD"], "EUR": rates["EUR"]}
