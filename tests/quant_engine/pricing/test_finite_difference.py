"""Crank-Nicolson solver against closed-form prices and a binomial tree."""

import numpy as np
import pytest

from quant_engine.pricing import black_scholes
from quant_engine.pricing.finite_difference import solve

OPTION = (100, 100, 1, 0.05, 0.0, 0.2)  # spot, strike, years, rate, dividend yield, volatility


@pytest.mark.parametrize("kind", ["call", "put"])
def test_european_matches_closed_form(kind):
    fd, price = solve(*OPTION, kind, nodes=1600), black_scholes.bs_price(*OPTION, kind)
    greeks = black_scholes.bs_greeks(*OPTION, kind)
    # Observed spatial error at 1600 nodes is about 4e-5 (second order, see below).
    assert fd["price"] == pytest.approx(price, abs=1e-4)
    assert fd["delta"] == pytest.approx(greeks["delta"], abs=1e-4)
    assert fd["gamma"] == pytest.approx(greeks["gamma"], abs=1e-4)


def test_second_order_convergence():
    exact = black_scholes.bs_price(*OPTION, "put")
    errors = [abs(solve(*OPTION, "put", nodes=n)["price"] - exact) for n in (200, 400, 800)]
    ratios = np.array(errors[:-1]) / np.array(errors[1:])
    assert np.all((ratios > 3.5) & (ratios < 4.5))  # error ~ C h^2 -> ratio 4


def test_american_put_matches_binomial_tree():
    fd = solve(*OPTION, "put", american=True, nodes=1600)
    tree = black_scholes.crr_price(*OPTION, n_steps=20000, option_type="put", american=True)
    # Tree error O(1/n) ~ 1e-4 at n = 20000, grid error ~ 5e-5.
    assert fd["price"] == pytest.approx(tree, abs=5e-4)
    european = black_scholes.bs_price(*OPTION, "put")
    assert fd["price"] > european + 0.4  # material early-exercise premium
    boundary = fd["exercise_boundary"]
    assert np.all(np.diff(boundary) <= 1e-9)  # critical price falls as maturity lengthens
    assert np.all(boundary < 100)


def test_critical_price_is_located_between_the_grid_nodes():
    fine, coarse = (
        solve(*OPTION, "put", american=True, n_space=n, n_time=1600) for n in (12_800, 400)
    )
    error = np.abs(np.array(coarse["exercise_boundary"]) - fine["exercise_boundary"])
    error = error[np.array(fine["tau_grid"]) > 0.1]
    # Distance between two nodes of the grid near the boundary: about 0.4.
    node = 80 * (coarse["spot_grid"][1] / coarse["spot_grid"][0] - 1)
    assert error.max() < 0.1 * node and error.mean() < 0.02 * node


def test_policy_iteration_and_psor_solve_the_same_problem():
    policy, psor = (
        solve(*OPTION, "put", american=True, solver=solver) for solver in ("policy", "psor")
    )
    # PSOR stops when a sweep changes the values by less than 1e-12 of the strike.
    assert policy["price"] == pytest.approx(psor["price"], abs=1e-7)
    np.testing.assert_allclose(policy["exercise_boundary"], psor["exercise_boundary"], rtol=1e-6)
    assert policy["iterations"] < psor["iterations"] / 10
    with pytest.raises(ValueError):
        solve(*OPTION, "put", american=True, solver="newton")


def test_american_call_without_dividends_equals_european():
    option = (100, 110, 1, 0.04, 0.0, 0.25, "call")
    fd, exact = solve(*option, american=True, nodes=1600), black_scholes.bs_price(*option)
    assert fd["price"] == pytest.approx(exact, abs=1e-4)
