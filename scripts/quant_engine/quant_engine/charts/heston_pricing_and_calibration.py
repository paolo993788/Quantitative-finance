"""Figures of the notebook on the Heston model, its pricing and its calibration."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from .elements import zero_line
from .style import (
    MINUS,
    MUTED,
    NOTEBOOK,
    SERIES,
    figure_headline,
    headline,
    label_ends,
    note,
    ordinal_colors,
    panel_key,
    percent_axis,
)


def risk_free_curve(rates: pd.DataFrame, date: pd.Timestamp):
    """Zero-coupon and forward rates by maturity, the two columns of `rates`, in percent."""
    colors = dict(zip(rates, SERIES))
    zero, last = rates.iloc[:, 0], rates.index[-1]
    fig, ax = plt.subplots(figsize=(9, 4))
    for name, line in rates.items():
        ax.plot(line, color=colors[name])
    ax.set(xlabel="maturity (years)", xlim=(0, last))
    percent_axis(ax)
    headline(
        ax,
        f"The euro AAA curve rises from {zero.iloc[0]:.1f}% to {zero.iloc[-1]:.1f}% over "
        f"{last:.0f} years",
        f"Svensson zero-coupon and instantaneous forward rates, ECB, {date:%d %B %Y}, continuously "
        "compounded",
    )
    label_ends(ax, dict(rates.items()), colors, fmt=lambda v: f"{v:.2f}%")
    return fig


def convergence(errors: pd.Series, order: float):
    """Error of the finite differences by number of nodes, against its theoretical slope."""
    nodes, first = errors.index.to_numpy(), errors.iloc[0]
    fig, ax = plt.subplots(figsize=(9, 4))
    theory = {"lw": 6, "alpha": 0.3, "label": f"slope of {MINUS}2 (theory)", "zorder": 1}
    (expected,) = ax.loglog(nodes, first * (nodes[0] / nodes) ** 2, color=MUTED, **theory)
    style = {"color": SERIES[0], "label": "Crank-Nicolson error", "zorder": 2}
    (actual,) = ax.loglog(nodes, errors, "o-", **style)
    ax.set_xticks(nodes, [f"{n:,}" for n in nodes])
    ax.minorticks_off()
    ax.set(xlabel="nodes in space and in time")
    headline(
        ax,
        f"Crank-Nicolson converges at order {order:.2f}, as theory predicts",
        "Absolute error of a European put against the Black-Scholes closed form, logarithmic "
        "scales",
        key=[actual, expected],
    )
    return fig


def discretisation_bias(table: pd.DataFrame, n_paths: int):
    """Monte Carlo less Fourier price by strike and number of steps a year, with 95% intervals.

    `table` has strikes and steps as index, and the columns `bias` and `std. error`.
    """
    fig, ax = plt.subplots(figsize=(9, 4.2))
    key = []
    for shift, strike in zip((0.93, 1.0, 1.075), table.index.unique(0)):  # keeps the bars apart
        rows = table.loc[strike]
        bars = {"yerr": 1.96 * rows["std. error"], "capsize": 3, "marker": "o", "ms": 5}
        key.append(ax.errorbar(shift / rows.index, rows["bias"], label=f"K = {strike:.0f}", **bars))
    zero_line(ax)
    steps = table.index.unique(1)
    ax.set_xscale("log")
    ax.set_xticks(1 / steps, [f"1/{n}" for n in steps])
    ax.minorticks_off()
    ax.set(xlabel="time step (years)")
    headline(
        ax,
        "The QE scheme is unbiased from about eight time steps a year",
        f"Monte Carlo minus Fourier price of a call with 95% intervals, {n_paths:,} paths, by time "
        "step and strike",
        key=key,
    )
    return fig


def smiles(panels: dict, base):
    """Implied volatility, %, by log-moneyness: one line for each case of each panel.

    `panels` maps the title of a panel to its lines by name, `base` has the parameters of the model.
    """
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6), width_ratios=[1.25, 1, 1])
    for ax, (title, cases) in zip(axes, panels.items()):
        colors = ordinal_colors(len(cases))
        lines = [
            ax.plot(line, color=color, label=name)[0]
            for (name, line), color in zip(cases.items(), colors)
        ]
        ax.set(title=title, xlabel="log-moneyness ln(K/F)")
        percent_axis(ax)
        panel_key(ax, lines, cols=3 if len(lines) == 5 else None)
    parameters = ("v0", "kappa", "theta", "sigma", "rho")
    values = ", ".join(f"{name} = {getattr(base, name):g}" for name in parameters)
    figure_headline(
        fig,
        "Correlation sets the skew, volatility of variance the curvature, and longer maturities "
        "flatten both",
        f"Implied volatility in the Heston model; base case: {values.replace('-', MINUS)}",
    )
    return fig


def calibration(volatilities: pd.DataFrame):
    """Market quotes, calibrated model and true smile, %, by maturity and moneyness."""
    styles = {
        "market quotes": {"marker": "o", "ls": "none", "ms": 4, "color": SERIES[0]},
        "calibrated model": {"ls": "-", "color": SERIES[1]},
        "true smile": {"ls": ":", "color": NOTEBOOK["ink"]},
    }
    maturities = volatilities.index.unique("maturity")
    fig, axes = plt.subplots(1, len(maturities), figsize=(12, 4), sharey=True)
    for ax, maturity in zip(axes, maturities):
        for name, style in styles.items():
            label = f"{name} (noisy)" if name == "market quotes" else name
            ax.plot(volatilities.loc[maturity, name], label=label, **style)
        ax.set(title=maturity)
    axes[0].set_xlabel("standardised moneyness")
    percent_axis(axes[0])
    figure_headline(
        fig,
        "The calibrated model reproduces the true smile from noisy quotes at every maturity",
        "Implied volatility by maturity and standardised moneyness",
        key=axes[0].get_lines(),
    )
    return fig


def american_put(boundary: pd.Series, premium: pd.Series, rate: float, volatility: float):
    """Critical price by time to maturity, and value of the early exercise by interest rate.

    `rate`, a decimal like the index of `premium`, is the rate of the market.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4))
    left.plot(boundary)
    left.set(xlabel="time to maturity (years)", xlim=(0, boundary.index[-1]), title=boundary.name)
    right.plot(100 * premium.index, premium, "o-")
    right.axvline(100 * rate, color=MUTED, lw=1.0, ls=":")
    text, top = f"ECB 1-year rate\n{100 * rate:.2f}%", (100 * rate, right.get_ylim()[1])
    note(right, text, top, dx=-5, dy=-2)
    right.set(xlabel="interest rate (%)", title="American minus European put, at the money")
    figure_headline(
        fig,
        "Early exercise of a put is worth nothing at zero or negative rates and grows with them",
        f"One-year put on a stock without dividends, volatility {volatility:.0%}, finite "
        "differences on an 800 x 800 grid",
    )
    return fig
