"""European and American options on a grid, by finite differences in C++.

The engine (cpp/finite_difference.hpp) is a Crank-Nicolson scheme on the logarithm of the price with
a Rannacher start. Early exercise is solved by policy iteration or by projected SOR.
"""

from __future__ import annotations

from .. import require_cpp


def solve(S, K, T, r, q, sigma, option_type="put", american=False, nodes=400, **options) -> dict:
    """Price, delta, gamma, values on the grid and critical price by time to maturity.

    The grid has `nodes` points in space and as many steps in time, unless `options` give another
    `n_space` or `n_time`. The other `options` are the width of the grid in standard deviations,
    `n_sd`, the `rannacher_steps`, the `solver`, "policy" or "psor", and the relaxation of the
    latter, `omega`.
    """
    grid = {"n_space": nodes, "n_time": nodes, **options}
    return require_cpp().bs_finite_difference(S, K, T, r, q, sigma, option_type, american, **grid)
