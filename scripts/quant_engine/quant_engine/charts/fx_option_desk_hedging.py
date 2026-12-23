"""Figures of the case study on the currency option sold to an exporter."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .elements import zero_line
from .style import (
    MUTED,
    NOTEBOOK,
    SERIES,
    figure_headline,
    headline,
    note,
    number_axis,
    panel_key,
    percent_axis,
)


def pnl_by_model(pnl: dict, ratio: float):
    """Distribution of the P&L, in EUR thousand, under each model of the exchange rate.

    `ratio` is the standard deviation under the last model over that under the first one.
    """
    bins = np.linspace(-150, 100, 126)
    fig, ax = plt.subplots(figsize=(9, 4.2))
    key = []
    for (name, sample), color in zip(pnl.items(), SERIES):
        density, _ = np.histogram(sample, bins, density=True)
        key.append(ax.stairs(density, bins, lw=1.6, color=color, label=name))
    ax.axvline(0, color=NOTEBOOK["axis"], lw=1.0)
    ax.set(xlabel="EUR thousand", xlim=(bins[0], bins[-1]), yticks=[])
    number_axis(ax, "x")
    headline(
        ax,
        f"Realistic volatility makes the hedged option {ratio:.1f} times riskier",
        "Distribution of the P&L of the short option, hedged daily at the fair volatility, "
        f"{len(sample):,} paths per model",
        key=key,
    )
    return fig


def hedging_frontier(table: pd.DataFrame):
    """Costs against risk by rebalancing frequency, from daily to monthly, in EUR thousand."""
    risk, costs = table["std. dev."], table["mean costs"]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.plot(risk, costs, "o-", ms=7, mec=NOTEBOOK["surface"], mew=2)
    for name in table.index:
        note(ax, name, (risk[name], costs[name]), dx=6, dy=5, va="baseline")
    ax.set_xlim(right=risk.max() * 1.12)
    ax.set_ylim(0, costs.max() * 1.15)
    ax.set(xlabel="standard deviation of the P&L, EUR thousand")
    saved, added = costs["daily"] - costs["monthly"], risk["monthly"] - risk["daily"]
    headline(
        ax,
        f"Hedging monthly instead of daily saves EUR {saved:.1f}k of costs and adds EUR "
        f"{added:.0f}k of risk",
        "Expected transaction costs, EUR thousand, against the risk of the P&L, by rebalancing "
        "frequency (GARCH-FHS)",
    )
    return fig


def quotes(table: pd.DataFrame, fair: float, recommended: float | None):
    """Expected P&L with its hurdle, EUR thousand, and probability of a loss by quoted volatility.

    The index of `table`, `fair` and `recommended`, the lowest quote that meets the hurdle, are
    volatilities in percent.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), width_ratios=[1.3, 1])
    left, right = axes  # one scale each: a second axis would suggest a relation between the two
    lines = {
        "expected P&L": (table["mean"], "o-", SERIES[0]),
        "cost of capital on the 97.5% ES": (table["hurdle"], "s-", SERIES[1]),
    }
    key = [
        left.plot(line / 1e3, style, ms=4, color=color, label=name)[0]
        for name, (line, style, color) in lines.items()
    ]
    zero_line(left)
    left.set(xlabel="quoted volatility", title="Expected P&L and its hurdle, EUR thousand")
    panel_key(left, key)
    right.plot(100 * table["P(loss)"], "o-", ms=4, color=SERIES[0])
    right.set(xlabel="quoted volatility", title="Probability that the trade loses money")
    right.set_ylim(0, None)
    percent_axis(right)
    for ax in axes:
        percent_axis(ax, "x")
    if recommended is None:
        title = "No quote on the grid pays for its capital"
    else:
        for ax in axes:
            ax.axvline(recommended, color=MUTED, lw=1, ls=":")
        text = f"recommended quote {recommended:.2f}%"
        note(right, text, (recommended, right.get_ylim()[1]), dx=5, dy=-4)
        title = (
            f"A {recommended:.2f}% quote, {recommended - fair:.2f} points above fair volatility, "
            "is the lowest that pays for its capital"
        )
    figure_headline(
        fig,
        title,
        "Short option hedged daily at the quoted volatility under GARCH-FHS dynamics, by quoted "
        "volatility",
    )
    return fig
