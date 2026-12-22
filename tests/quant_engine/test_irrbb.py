"""Interest-rate risk in the banking book: regulatory scenarios, cash flows and changes in EVE and NII."""

import math

import numpy as np
import pandas as pd
import pytest

from quant_engine import irrbb
from quant_engine.curves import SvenssonCurve


def test_bcbs_scenarios_and_floor():
    t = np.array([0.0, 4.0, 1000.0])
    sc = irrbb.bcbs_scenarios(t)
    assert sc["parallel up"][0] == pytest.approx(0.02) and sc["parallel down"][2] == pytest.approx(-0.02)
    assert sc["short rates up"][0] == pytest.approx(0.025) and sc["short rates up"][1] == pytest.approx(0.025 / math.e)
    assert sc["steepener"][0] == pytest.approx(-0.65 * 0.025) and sc["steepener"][2] == pytest.approx(0.9 * 0.01)
    assert sc["flattener"][0] == pytest.approx(0.8 * 0.025) and sc["flattener"][2] == pytest.approx(-0.6 * 0.01)
    np.testing.assert_allclose(irrbb.eba_floor([0.0, 25.0, 50.0, 60.0]), [-0.015, -0.0075, 0.0, 0.0])
    np.testing.assert_allclose(irrbb.eba_floor([0.0], base_rates=[-0.02]), [-0.02])


def test_delta_eve_of_a_zero_coupon_and_floor():
    base = np.array([0.0])
    res = irrbb.delta_eve([10.0], [100.0], base, {"up": [0.02], "down": [-0.02]})
    assert res["up"] == pytest.approx(100 * (math.exp(-0.02 * 10) - 1), rel=1e-12)
    floored = -0.015 + 0.0003 * 10    # -1.2% at 10 years: the -2% shock is floored
    assert res["down"] == pytest.approx(100 * (math.exp(-floored * 10) - 1), rel=1e-12)
    unfloored = irrbb.delta_eve([10.0], [100.0], base, {"down": [-0.02]}, floor=False)
    assert unfloored["down"] == pytest.approx(100 * (math.exp(0.02 * 10) - 1), rel=1e-12)


def test_cash_flow_generators():
    times, amounts = irrbb.annuity_cashflows(1000.0, 0.03, 20, freq=12)
    assert np.sum(amounts / (1 + 0.03 / 12) ** np.arange(1, 241)) == pytest.approx(1000.0, rel=1e-12)
    times, amounts = irrbb.bullet_cashflows(100.0, 0.04, 5, freq=1)
    assert list(times) == [1, 2, 3, 4, 5] and amounts[-1] == pytest.approx(104.0)


def test_mortgage_cash_flows_with_prepayment():
    t0, a0 = irrbb.annuity_cashflows(100.0, 0.036, 25, freq=12)
    t, a, principal = irrbb.mortgage_cashflows(100.0, 0.036, 25, cpr=0.0)
    np.testing.assert_allclose(a, a0, rtol=1e-12)
    for cpr in (0.05, 0.2):
        t, a, principal = irrbb.mortgage_cashflows(100.0, 0.036, 25, cpr=cpr)
        assert principal.sum() == pytest.approx(100.0, rel=1e-12)
        # prepayment at par: discounting at the loan rate returns the notional whatever the CPR
        assert np.sum(a / (1 + 0.036 / 12) ** np.arange(1, a.size + 1)) == pytest.approx(100.0, rel=1e-12)
    faster = irrbb.mortgage_cashflows(100.0, 0.036, 25, cpr=0.2)
    assert np.sum(faster[0] * faster[2]) < np.sum(t0 * irrbb.mortgage_cashflows(100.0, 0.036, 25)[2])


def test_deposit_slotting_swap_and_nii():
    t, a = irrbb.non_maturity_deposit_cashflows(100.0, 0.7, 5)
    assert a.sum() == pytest.approx(100.0) and a[0] == pytest.approx(30.0)
    assert np.sum(t[1:] * a[1:]) / 70.0 == pytest.approx(2.5 + 1 / 24)
    curve = SvenssonCurve(2.6, -0.6, -1.2, 1.5, 1.8, 12.0)
    k = irrbb.par_swap_rate(curve.zero_rate, 10)
    times, amounts = irrbb.payer_swap_cashflows(50.0, k, 10, curve.zero_rate)
    assert irrbb.present_value(times, amounts, curve.zero_rate(times)) == pytest.approx(0.0, abs=1e-10)
    up = irrbb.present_value(times, amounts, curve.zero_rate(times) + 0.01)
    assert up > 0    # a payer swap gains when rates rise
    shock = lambda x: np.full_like(np.asarray(x, dtype=float), 0.02)
    assert irrbb.delta_nii([0.25, 0.0, 2.0], [100.0, -50.0, 30.0], [1.0, 0.5, 1.0], shock) == pytest.approx(
        100 * 0.02 * 0.75 - 50 * 0.5 * 0.02 * 1.0)


def test_delta_eve_book_matches_fixed_cash_flows():
    curve = SvenssonCurve(2.6, -0.6, -1.2, 1.5, 1.8, 12.0)
    times, amounts = irrbb.bullet_cashflows(100.0, 0.03, 7)
    book = irrbb.delta_eve_book(lambda name: (times, amounts), curve.zero_rate)
    fixed = irrbb.delta_eve(times, amounts, curve.zero_rate(times), irrbb.bcbs_scenarios(times))
    pd.testing.assert_series_equal(book, fixed)
