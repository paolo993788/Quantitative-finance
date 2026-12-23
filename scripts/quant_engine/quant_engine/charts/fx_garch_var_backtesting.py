"""Figures of the notebook on the market risk of a currency portfolio."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from .style import (
    DASH,
    MUTED,
    NEGATIVE,
    SERIES,
    figure_headline,
    headline,
    label_ends,
    panel_key,
    percent_axis,
    signed,
)


def rates_and_returns(value: pd.DataFrame, portfolio: pd.Series):
    """Value in euro of each currency, 1 on the first day, and daily returns of the portfolio, %."""
    colors = dict(zip(value, SERIES))
    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 6.6), sharex=True)
    for name, line in value.items():
        top.plot(line, color=colors[name], lw=1.1)
    top.margins(x=0)
    top.set_title("Euro value of one unit of foreign currency, 1 on the first day")
    bottom.plot(portfolio, lw=0.5, color=SERIES[0])
    bottom.set_title("Daily return of the equally weighted portfolio")
    percent_axis(bottom)
    largest = portfolio.abs().idxmax()
    figure_headline(
        fig,
        f"Slow trends and rare jumps: the largest daily move was {signed(portfolio[largest])}% on "
        f"{largest:%d %B %Y}",
    )
    label_ends(top, dict(value.items()), colors, fmt=lambda v: f"{v:.2f}")
    return fig


def conditional_volatility(volatility: pd.Series, impact: pd.DataFrame):
    """Volatility of the portfolio, % a year, and next-day variance after a shock by model."""
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2), width_ratios=[2, 1])
    left.plot(volatility, lw=0.9, color=SERIES[0])
    left.set_title("Conditional volatility of the portfolio, GJR-t model")
    left.set_ylim(0, None)
    left.margins(x=0)
    percent_axis(left)
    curves = [
        right.plot(line, ls=style, label=name)[0]
        for (name, line), style in zip(impact.items(), ("-", "--"))
    ]
    right.set(title="Next-day variance after a shock", xlabel="shock of the day (%)")
    panel_key(right, curves)
    figure_headline(
        fig,
        f"Volatility clusters, from {volatility.min():.1f}% to {volatility.max():.1f}% a year, "
        f"highest in {volatility.idxmax():%B %Y}",
        "Full-sample estimates with Student-t innovations; positive and negative shocks have "
        "almost the same effect",
    )
    return fig


def var_forecasts(losses: pd.Series, var: pd.DataFrame, tested: str):
    """Losses and VaR forecasts at 99%, % of the portfolio, with the exceptions of one model."""
    hits = losses[losses > var[tested]]
    fig, ax = plt.subplots(figsize=(10, 4.8))
    key = ax.plot(losses, color=MUTED, lw=0.5, alpha=0.6, label="realised loss")
    for name, line in var.items():
        key += ax.plot(line, lw=1.0, label=f"VaR {name}")
    mark = {"color": NEGATIVE, "ms": 5, "mew": 1.5, "label": f"exception ({tested})"}
    key += ax.plot(hits, "x", **mark)
    ax.margins(x=0)
    percent_axis(ax)
    headline(
        ax,
        f"The 99% {tested} VaR was exceeded on {len(hits)} of {len(losses):,} days "
        f"({len(hits) / len(losses):.2%}, against 1% expected)",
        "One-day 99% VaR forecasts and realised losses, share of the portfolio (gains are "
        "negative)",
        key=key,
    )
    return fig


def capital(measures: pd.DataFrame, stress: dict, frtb: float, basel25: float):
    """Risk measures over 10 days (`capital.risk_measures`) and the period of stress, %.

    `frtb` and `basel25` are the capital charges, % of the book.
    """
    es, var = measures["es"].dropna(), measures["var"]
    fig, ax = plt.subplots(figsize=(10, 4.4))
    # The stressed ES is the maximum so far of the trailing one, so the two coincide while the worst
    # window is in the trailing year: the trailing ES is drawn on top to stay visible there.
    lines = (
        (measures["stressed es"].dropna(), SERIES[1], 2.2, "97.5% ES, worst 12 months so far", 2),
        (es, SERIES[0], 1.1, "97.5% ES, last 12 months", 3),
        (var, SERIES[2], 1.1, "99% VaR (Basel 2.5)", 3),
    )
    key = [
        ax.plot(line, lw=lw, color=color, label=name, zorder=zorder)[0]
        for line, color, lw, name, zorder in lines
    ]
    band = {"color": NEGATIVE, "alpha": 0.12, "lw": 0, "label": "stressed period"}
    key.append(ax.axvspan(stress["start"], stress["end"], **band))
    ax.set_ylim(0, None)
    ax.margins(x=0)
    percent_axis(ax)
    headline(
        ax,
        f"The {stress['start']:%Y}{DASH}{stress['end']:%y} stress sets FRTB capital at {frtb:.1f}% "
        f"of the book, against {basel25:.1f}% under Basel 2.5",
        "Risk measures over 10 days that drive market-risk capital, share of the book",
        key=key,
    )
    return fig
