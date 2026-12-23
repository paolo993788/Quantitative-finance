"""Supervisory scenarios, floor and changes in economic value and in net interest income."""

import math

import numpy as np
import pandas as pd
import pytest

from quant_engine.rates import cashflows, irrbb
from quant_engine.rates.curves import SvenssonCurve


def test_scenarios_at_the_two_ends_of_the_curve():
    t = np.array([0.0, 4.0, 1000.0])
    shocks = pd.DataFrame(irrbb.bcbs_scenarios(t), index=t)
    assert list(shocks) == irrbb.SCENARIOS
    np.testing.assert_allclose(shocks["parallel up"], 0.02)
    np.testing.assert_allclose(shocks["parallel down"], -0.02)
    np.testing.assert_allclose(shocks["short rates up"], [0.025, 0.025 / math.e, 0.0], atol=1e-15)
    np.testing.assert_allclose(shocks["short rates down"], -shocks["short rates up"])
    np.testing.assert_allclose(shocks["steepener"].iloc[[0, 2]], [-0.65 * 0.025, 0.9 * 0.01])
    np.testing.assert_allclose(shocks["flattener"].iloc[[0, 2]], [0.8 * 0.025, -0.6 * 0.01])


def test_floor_rises_to_zero_and_never_exceeds_the_base_rates():
    np.testing.assert_allclose(irrbb.eba_floor([0, 25, 50, 60]), [-0.015, -0.0075, 0.0, 0.0])
    np.testing.assert_allclose(irrbb.eba_floor([0.0], base_rates=[-0.02]), [-0.02])
    rates = irrbb.shocked_rates([10.0, 10.0], [0.0, -0.03], -0.02)
    np.testing.assert_allclose(rates, [-0.012, -0.03])  # -1.2% at 10 years, or the base rate
    np.testing.assert_allclose(irrbb.shocked_rates([10.0], [0.0], -0.02, floor=False), -0.02)


def test_change_in_value_of_a_zero_coupon_bond():
    def flat(times):
        return np.zeros_like(times)

    def bond(scenario):
        return [10.0], [100.0]

    change = irrbb.delta_eve(bond, flat)
    assert change["parallel up"] == pytest.approx(100 * (math.exp(-0.2) - 1), rel=1e-12)
    assert change["parallel down"] == pytest.approx(100 * (math.exp(0.12) - 1), rel=1e-12)  # floor
    free = irrbb.delta_eve(bond, flat, floor=False)
    assert free["parallel down"] == pytest.approx(100 * (math.exp(0.2) - 1), rel=1e-12)


def test_change_in_value_when_the_cash_flows_depend_on_the_scenario():
    zero = SvenssonCurve(2.6, -0.6, -1.2, 1.5, 1.8, 12.0).zero_rate
    times, amounts = cashflows.bullet(100.0, 0.03, 7)

    def bond(scenario):
        return times, amounts * (2 if scenario == "steepener" else 1)

    change = irrbb.delta_eve(bond, zero)
    value = cashflows.present_value(times, amounts, zero(times))
    for name, shock in irrbb.bcbs_scenarios(times).items():
        rates = irrbb.shocked_rates(times, zero(times), shock)
        after = cashflows.present_value(times, amounts, rates) * (2 if name == "steepener" else 1)
        assert change[name] == pytest.approx(after - value, rel=1e-12)


def test_change_in_income_from_the_repricing_gap():
    def shock(times):
        return np.full_like(times, 0.02)

    # The third position reprices after the horizon.
    change = irrbb.delta_nii([0.25, 0.0, 2.0], [100.0, -50.0, 30.0], shock)
    assert change == pytest.approx(100 * 0.02 * 0.75 - 50 * 0.02 * 1.0)
