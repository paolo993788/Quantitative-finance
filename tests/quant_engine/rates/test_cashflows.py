"""Cash flows of the positions of a bank, against the identities that define them."""

import numpy as np
import pytest

from quant_engine.rates import cashflows
from quant_engine.rates.curves import SvenssonCurve

ZERO = SvenssonCurve(2.6, -0.6, -1.2, 1.5, 1.8, 12.0).zero_rate


def test_annuity_and_bullet():
    _, amounts = cashflows.annuity(1000.0, 0.03, 20)
    discount = (1 + 0.03 / 12) ** -np.arange(1, 241)
    assert np.sum(amounts * discount) == pytest.approx(1000.0, rel=1e-12)
    times, amounts = cashflows.bullet(100.0, 0.04, 5)
    assert times.tolist() == [1, 2, 3, 4, 5] and amounts.tolist() == [4, 4, 4, 4, 104]


def test_mortgages_with_prepayments():
    _, scheduled = cashflows.annuity(100.0, 0.036, 25)
    _, amounts, _ = cashflows.mortgages(100.0, 0.036, 25)
    np.testing.assert_allclose(amounts, scheduled, rtol=1e-12)
    discount = (1 + 0.036 / 12) ** -np.arange(1, 301)
    lives = []
    for cpr in (0.0, 0.05, 0.2):
        times, amounts, principal = cashflows.mortgages(100.0, 0.036, 25, cpr)
        assert principal.sum() == pytest.approx(100.0, rel=1e-12)
        # Prepayment at par: discounting at the rate of the loan returns the notional at any CPR.
        assert np.sum(amounts * discount) == pytest.approx(100.0, rel=1e-12)
        lives.append(np.sum(times * principal))
    assert lives[0] > lives[1] > lives[2]
    # After a year a CPR of 20% has repaid a fifth of the loans that would be left without it.
    left = [100.0 - cashflows.mortgages(100.0, 0.036, 25, c)[2][:12].sum() for c in (0.0, 0.2)]
    assert left[1] == pytest.approx(0.8 * left[0], rel=1e-12)
    _, amounts, principal = cashflows.mortgages(120.0, 0.0, 1)
    np.testing.assert_allclose(amounts, 10.0)  # without interest the principal is repaid evenly
    np.testing.assert_allclose(principal, 10.0)


def test_deposits_run_off_overnight_and_evenly():
    times, amounts = cashflows.deposits(100.0, 0.7, 5)
    assert amounts.sum() == pytest.approx(100.0) and amounts[0] == pytest.approx(30.0)
    assert np.sum(times[1:] * amounts[1:]) / 70.0 == pytest.approx(2.5 + 1 / 24)


@pytest.mark.parametrize("freq", [1, 2])
def test_par_swap_is_worth_nothing_and_gains_when_rates_rise(freq):
    rate = cashflows.par_swap_rate(ZERO, 10, freq)
    times, amounts = cashflows.payer_swap(50.0, rate, 10, ZERO, freq=freq)
    assert cashflows.present_value(times, amounts, ZERO(times)) == pytest.approx(0.0, abs=1e-10)
    assert cashflows.present_value(times, amounts, ZERO(times) + 0.01) > 0
