"""Figures of the case study on the euro yield curve and the interest-rate risk of a bank."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..rates import irrbb
from .elements import error_axes, zero_line
from .style import (
    MUTED,
    NEGATIVE,
    NOTEBOOK,
    SERIES,
    figure_headline,
    headline,
    label_ends,
    ordinal_colors,
    percent_axis,
)

# Three colours for six scenarios: opposite shocks share one, solid for up or steepening.
SCENARIOS = dict(zip(irrbb.SCENARIOS, [(c, ls) for c in SERIES[:3] for ls in ("-", "--")]))

# --------------------------------------------------------------------------- yield curve


def zero_curves(yields: pd.DataFrame, maturities: list, dates: list):
    """Zero rates over time at some maturities, and the whole curve on some dates, in percent."""
    shown = {f"{m:g} years": yields[m] for m in maturities}
    colors = dict(zip(shown, SERIES))
    days = [yields.loc[:date].iloc[-1] for date in dates]
    curves = {f"{day.name:%b %Y}": day for day in days}
    shades = dict(zip(curves, ordinal_colors(len(curves))))  # one hue, darker for recent dates
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[1.35, 1])
    for name, line in shown.items():
        left.plot(line, lw=1.2, color=colors[name])
    left.set_title("Zero rates by maturity")
    left.margins(x=0)
    for name, curve in curves.items():
        right.plot(curve, marker="o", ms=3, color=shades[name])
    right.set(title="Zero curves on six dates (darker = more recent)", xlabel="maturity (years)")
    right.set_xlim(0, yields.columns[-1])
    for ax in (left, right):
        zero_line(ax)
        percent_axis(ax)
    figure_headline(fig, _negative_rates(yields[2.0]))
    label_ends(left, shown, colors, fmt=lambda v: f"{v:.1f}%")
    label_ends(right, curves, shades)
    return fig


def _negative_rates(rate: pd.Series) -> str:
    """Title on the months in which the 2-year rate was negative."""
    negative = rate < 0
    if not negative.any():  # for example on synthetic data
        low, high = rate.min(), rate.max()
        return f"The 2-year rate was never negative: it ranged from {low:.1f}% to {high:.1f}%"
    spells = rate[negative].groupby((~negative).cumsum()[negative])
    start, end = max(
        ((spell.index[0], spell.index[-1]) for _, spell in spells),
        key=lambda ends: ends[1] - ends[0],
    )
    return (
        f"The 2-year euro rate was negative for {negative.sum()} months, without a break from "
        f"{start:%B %Y} to {end:%B %Y}"
    )


def components(loadings: pd.DataFrame, explained: pd.Series, factors: pd.DataFrame):
    """Principal components of the changes in the curve beside the Nelson-Siegel factors.

    `loadings` and `factors` have maturities as rows, `explained` the shares of the variance.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
    key = []
    for name in factors:
        label = f"{name} ({100 * explained[name]:.1f}% of the variance)"
        key += axes[0].plot(loadings[name], marker="o", ms=3, label=label)
        axes[1].plot(factors[name], marker="o", ms=3)
    axes[0].set_title("Principal components of monthly changes")
    axes[1].set_title("Nelson-Siegel factors (slope with the sign changed)")
    for ax in axes:
        ax.set_xlabel("maturity (years)")
        zero_line(ax)
        ax.set_xlim(0, factors.index[-1] + 0.5)
    share = sum(explained[name] for name in factors)
    figure_headline(
        fig,
        f"Level, slope and curvature explain {100 * share:.1f}% of monthly curve changes, with "
        "Nelson-Siegel shapes",
        "Loadings by maturity: the effect of each component on the zero rates",
        key=key,
    )
    return fig


def factors(estimates: dict):
    """Nelson-Siegel factors, percentage points, estimated in different ways.

    `estimates` maps the name of each method to a table with one column for each factor.
    """
    names = next(iter(estimates.values())).columns
    fig, axes = plt.subplots(1, len(names), figsize=(11, 4), sharey=True)
    for ax, name in zip(axes, names):
        lines = [ax.plot(t[name], lw=1.2, label=method)[0] for method, t in estimates.items()]
        zero_line(ax)
        ax.set_title(name.capitalize())
        ax.margins(x=0)
    percent_axis(axes[0])
    figure_headline(
        fig,
        "Both methods give similar levels and slopes; curvature is the least precisely estimated",
        "Nelson-Siegel factors, percentage points",
        key=lines,
    )
    return fig


def forecast_regimes(ratios: pd.DataFrame, horizon: int):
    """Errors of the forecasts relative to no change, by maturity, in each regime.

    `ratios` comes from `forecasting.relative_rmse`; the names of the regimes start with their
    years.
    """
    table = ratios.xs(horizon, level="horizon")
    regimes = list(table.index.unique("period"))
    fig, axes = plt.subplots(1, len(regimes), figsize=(11, 4.4), sharey=True)
    for ax, regime in zip(axes, regimes):
        lines = [
            ax.plot(row, marker="o", ms=4, label=m)[0] for m, row in table.loc[regime].iterrows()
        ]
        zero_line(ax, 1)
        error_axes(ax, table.columns, [f"{m:g}" for m in table.columns])
        ax.set(title=regime, xlabel="maturity (years)")
    first, second = (regime[:9] for regime in regimes)
    beat = ["beat" if table.loc[regime].min(axis=None) < 1 else "lost to" for regime in regimes]
    claim = (
        f"{beat[0]} no change in {first} and in {second}"
        if beat[0] == beat[1]
        else f"{beat[0]} no change in {first} and {beat[1]} it in {second}"
    )
    figure_headline(
        fig,
        f"The best Nelson-Siegel forecasts {claim}",
        f"{horizon}-month root mean squared error relative to the random walk (below 1 = more "
        "accurate), logarithmic scale",
        key=lines,
    )
    return fig


# --------------------------------------------------------------------------- banking book


def scenarios(curve, date: pd.Timestamp):
    """Supervisory shocks, in basis points, and the zero curves after them, in percent."""
    grid = np.linspace(0.05, 30, 300)
    base, shocks = curve.zero_rate(grid), irrbb.bcbs_scenarios(grid)
    floor = irrbb.eba_floor(grid, base)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.6))
    key = []
    for name, shock in shocks.items():
        color, ls = SCENARIOS[name]
        key += left.plot(grid, 1e4 * shock, color=color, ls=ls, label=name)
        right.plot(grid, 100 * np.maximum(base + shock, floor), color=color, ls=ls)
    key += right.plot(grid, 100 * base, color=NOTEBOOK["ink"], lw=2.2, label="base curve")
    key += right.plot(grid, 100 * floor, color=MUTED, ls=":", label="EBA floor")
    left.set_title("Shocks to the zero rates, bp")
    right.set_title("Zero curves after the shocks and the floor")
    percent_axis(right)
    for ax in (left, right):
        ax.set_xlabel("maturity (years)")
        zero_line(ax)
        ax.set_xlim(0, 30)
    largest = max(float(np.abs(1e4 * shock).max()) for shock in shocks.values())
    binds = any((base + shock < floor).any() for shock in shocks.values())
    figure_headline(
        fig,
        f"The six supervisory shocks move euro rates by up to {round(largest, -1):.0f} bp; the EBA "
        f"floor {'binds' if binds else 'does not bind'} at today's rates",
        "Standardised scenarios of the Basel Committee for the euro, applied to the ECB curve of "
        f"{date:%d %B %Y}",
        key=key,
        key_cols=4,
    )
    return fig


def _outlier_limit(ax, limit: float):
    """Threshold of the supervisory outlier test; returns its line."""
    label = "outlier threshold (15% of Tier 1)"
    return ax.axhline(limit, color=NEGATIVE, ls=":", lw=1.4, label=label)


def historical_eve(history: pd.Series, scenarios: pd.Series, limit: float):
    """Change in EVE of the unhedged book with the past moves of the curve, EUR million."""
    worst = scenarios.min()
    fig, ax = plt.subplots(figsize=(10, 4.2))
    key = ax.plot(history, color=SERIES[0], label="historical 12-month curve moves")
    label = f"worst supervisory scenario ({scenarios.idxmin()})"
    key.append(ax.axhline(worst, color=SERIES[1], ls="--", lw=1.4, label=label))
    key.append(_outlier_limit(ax, limit))
    zero_line(ax)
    ax.margins(x=0)
    headline(
        ax,
        f"The year to {history.idxmin():%B %Y} would cost today's book "
        f"{'more' if history.min() < worst else 'less'} than the worst supervisory shock",
        "Change in the economic value of equity of today's unhedged balance sheet, EUR million",
        key=key,
    )
    return fig


def hedges(eve: dict, history: dict, limit: float):
    """Change in EVE, EUR million, in the scenarios and in history, by design of the hedge.

    `eve` and `history` map names to series; the first one is the unhedged book and the last one of
    `eve` the chosen hedge, whose name starts with its letter.
    """
    order = (0, 1, 3, 2)  # the colours of the designs in `history`
    colors = {name: SERIES[k] for name, k in zip(history, order)}
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.8), sharey=True)
    for i, (name, values) in enumerate(eve.items()):
        x = np.arange(len(values))
        left.bar(x + (i - 1) * 0.27, values, 0.27, color=colors[name])
    left.set_xticks(x, [s.replace("short rates", "short").replace(" ", "\n") for s in values.index])
    left.set_title("Supervisory scenarios")
    key = [
        right.plot(line, lw=1.2, color=colors[name], label=name)[0]
        for name, line in history.items()
    ]
    right.set_title("Historical 12-month curve moves")
    right.margins(x=0)
    for ax in (left, right):
        zero_line(ax)
        threshold = _outlier_limit(ax, limit)
    unhedged, *_, hedged = (-values.min() for values in eve.values())
    figure_headline(
        fig,
        f"Hedge {list(eve)[-1][0]} cuts the worst supervisory loss from EUR {unhedged:.1f} to "
        f"{hedged:.1f} million and holds up in history",
        "Change in the economic value of equity, EUR million",
        key=[*key, threshold],
        key_cols=3,
    )
    return fig
