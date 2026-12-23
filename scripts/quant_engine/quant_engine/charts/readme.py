"""Charts of the README, from the same data, models and seeds as the notebooks.

    python -m quant_engine.charts.readme                  # all of them, in docs/figures/
    python -m quant_engine.charts.readme --only hedging_pnl --out outputs/figures
    python -m quant_engine.charts.readme --synthetic      # offline check on random data

Each figure is saved in a light and a dark variant; the README selects one with <picture>.
"""

from __future__ import annotations

import argparse
from functools import cached_property
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .. import data
from ..notebook import PLACEHOLDER
from ..pricing.hedging import pnl_summary
from ..pricing.option_desk import MODELS, OptionDesk, interest_rates
from ..rates import banking_book, forecasting
from ..rates.curves import SvenssonCurve, zero_curves
from ..risk import backtesting, garch, measures
from .elements import error_axes
from .style import (
    DASH,
    DOTTED,
    axis_titles,
    blend,
    canvas,
    compose,
    fill_key,
    line_key,
    note,
    number,
    number_axis,
    panel_title,
    render,
    signed,
)

# Settings of the notebooks.
DATE = "2025-12-31"  # valuation date and end of the samples
FX_START, CURVE_START = "1999-01-04", "2004-09-01"
WINDOW, REFIT_EVERY = 1000, 20  # of the GARCH models, business days
MATURITIES = [0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30]  # years
FIRST_ORIGIN, HORIZON = "2014-12-31", 12  # of the forecasts of the yield curve, months
REGIMES = {
    "2015-2021": ("2015-01-01", "2021-12-31"),
    "2022-2025": ("2022-01-01", "2025-12-31"),
}
CURVE = "Source: ECB euro area yield curve (AAA), Svensson parameters"


class Inputs:
    """Data and results that the figures need, computed once and only if a figure asks for them."""

    def __init__(self, official: bool = True, n_paths: int = 200_000):
        self.official, self.n_paths = official, n_paths
        self.data = data if official else data.synthetic

    def source(self, text: str) -> str:
        """The source of a figure, or a warning if the data are synthetic."""
        return text if self.official else PLACEHOLDER

    @cached_property
    def desk(self) -> OptionDesk:
        """The option desk of the case study."""
        rates = self.data.fx_rates(("USD",), end=DATE)["USD"].dropna()
        interest = interest_rates(self.data, DATE, OptionDesk.days / 252)
        return OptionDesk.from_history(
            rates, interest["USD"], interest["EUR"], n_paths=self.n_paths
        )

    @cached_property
    def svensson(self) -> pd.DataFrame:
        """Daily parameters of the yield curve."""
        return self.data.svensson_parameters(CURVE_START, DATE)


# --------------------------------------------------------------------------- option desk


def _density(sample, grid, bandwidth: float) -> np.ndarray:
    """Density of a large sample on a regular grid: histogram smoothed with a normal kernel."""
    step = grid[1] - grid[0]
    counts, _ = np.histogram(sample, bins=np.r_[grid - step / 2, grid[-1] + step / 2])
    x = np.arange(-4 * bandwidth, 4 * bandwidth + step, step)
    kernel = np.exp(-0.5 * (x / bandwidth) ** 2)
    return np.convolve(counts, kernel / kernel.sum(), mode="same") / (len(sample) * step)


def hedging_pnl(t: dict, d: Inputs):
    """P&L of the hedged option under three models of the exchange rate, one row for each."""
    names = (
        "Constant volatility (GBM)",
        "Stochastic volatility (Heston)",
        "GARCH with historical shocks (FHS)",
    )
    pnl = {name: d.desk.hedge(model)["pnl"] / 1e3 for name, model in zip(names, MODELS)}
    grid = np.arange(-300.0, 151.0)
    density = {name: _density(sample, grid, 2.5) for name, sample in pnl.items()}
    es = {name: pnl_summary(sample)["ES 97.5%"] for name, sample in pnl.items()}
    top = max(values.max() for values in density.values())
    base = {name: 1.12 * top * k for k, name in enumerate(reversed(names))}  # the first on top
    fig, ax = canvas(5.4)
    for (name, y), color in zip(density.items(), t["series"]):
        y0, shown = base[name], y > 0.004 * top  # beyond, the curve is the baseline
        band = blend(color, t["surface"], t["band"][1])
        ax.fill_between(grid[shown], y0, y0 + y[shown], color=band, lw=0, zorder=2)
        ax.plot(grid[shown], y0 + y[shown], color=color, lw=2.0, zorder=3)
        ax.axhline(y0, color=t["axis"], lw=0.8, zorder=1)
        mark = {"mec": t["surface"], "mew": 1.8, "zorder": 6, "clip_on": False}
        ax.plot([-es[name]], [y0], "o", ms=9, color=color, **mark)
        style = {"fontsize": 10.5, "weight": "bold", "color": t["ink"]}
        note(ax, f"ES {number(-es[name])}", (-es[name], y0), dy=10, t=t, **style)
    ax.axvline(0, color=t["axis"], lw=0.9, ls=DOTTED, zorder=1)
    ax.set_xlim(-190, 90)
    ax.set_ylim(-0.02 * top, 1.12 * top * len(density))
    labels = [name.replace(" (", "\n(") for name in base]
    ax.set_yticks(list(base.values()), labels, va="bottom", linespacing=1.3)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    number_axis(ax, "x")
    first, *_, last = es.values()
    compose(
        fig,
        ax,
        t,
        "Constant volatility understates the tail risk of the hedge by a factor of "
        f"{last / first:.0f}",
        "P&L of a six-month EUR call on EUR 10 million, sold to an exporter and delta-hedged "
        "daily, EUR thousand. The dot marks\n"
        "the expected shortfall (ES), the mean of the worst 2.5% of 200,000 simulated paths",
        d.source(
            "Source: ECB euro reference rates and AAA yield curve; US Treasury bill (FRED DTB3); "
            "same premium and random seed (20251231) for the three models"
        ),
    )
    return fig


def hedging_frontier(t: dict, d: Inputs):
    """Risk and costs of the hedge by rebalancing frequency."""
    days = {"daily": 1, "every 2 days": 2, "weekly": 5, "every 2 weeks": 10, "monthly": 21}
    runs = {name: d.desk.hedge(rebalance_every=k) for name, k in days.items()}
    risk = pd.Series({name: run["pnl"].std() for name, run in runs.items()}) / 1e3
    cost = pd.Series({name: run["costs"].mean() for name, run in runs.items()}) / 1e3
    color = t["series"][0]
    fig, ax = canvas(5.0)
    ax.plot(risk, cost, color=color, lw=2.2, zorder=3)
    ax.plot(risk, cost, "o", ms=9, color=color, mec=t["surface"], mew=2, zorder=4, ls="none")
    for name in days:
        point, title = (risk[name], cost[name]), name[0].upper() + name[1:]
        note(ax, f"risk {point[0]:.0f}, cost {point[1]:.1f}", point, dx=5, dy=8, t=t)
        style = {"fontsize": 10, "weight": "bold", "color": t["ink"]}
        note(ax, title, point, dx=5, dy=21, t=t, **style)
    ax.grid(axis="x", visible=True)
    ax.set_xlim(5 * np.floor(risk.min() / 5) - 1, risk.max() + 7)
    ax.set_ylim(0, 1.25 * cost.max())
    number_axis(ax)
    x, y = "Standard deviation of the hedged P&L", "Expected transaction costs"
    axis_titles(ax, t, f"{x}, EUR thousand", f"{y}, EUR thousand")
    cut = 1 - risk["daily"] / risk["monthly"]
    extra = 100 * round(10 * (cost["daily"] - cost["monthly"]))
    compose(
        fig,
        ax,
        t,
        f"Hedging daily, not monthly, cuts risk by {cut:.0%} for EUR {extra:,.0f} more in costs",
        "The option of the previous chart under GARCH dynamics with historical shocks, by "
        "rebalancing frequency (same random paths)",
        d.source(
            "Source: ECB euro reference rates and AAA yield curve; US Treasury bill (FRED DTB3)"
        ),
    )
    return fig


# --------------------------------------------------------------------------- market risk


def var_exceptions(t: dict, d: Inputs):
    """Exceptions of the 99% VaR by year, with the zones of the Basel traffic-light test."""
    returns = measures.currency_returns(d.data.fx_rates(start=FX_START, end=DATE).dropna())[
        "portfolio"
    ]
    gjr = garch.rolling_forecast(returns, WINDOW, REFIT_EVERY, alphas=(0.01, 0.025))
    var = pd.DataFrame({
        "Historical simulation (500 days)": measures.rolling_var_es(returns, 500, 0.01)[
            "var"
        ].shift(1),
        "Filtered historical simulation (GJR-GARCH)": gjr["fhs_var_0.01"],
    }).reindex(gjr.index)
    exceptions = backtesting.exceptions_by_year(returns, var)
    zones = [(5, t["series"][0]), (10, t["series"][3]), (np.inf, t["negative"])]
    expected = backtesting.EXPECTED_EXCEPTIONS
    fig, axes = canvas(4.9, 2)
    for ax, (name, counts) in zip(axes, exceptions.items()):
        colors = [next(color for limit, color in zones if n < limit) for n in counts]
        ax.bar(counts.index, counts, 0.74, color=colors, zorder=3)
        ax.axhline(expected, color=t["ink2"], lw=1.0, ls=DOTTED, zorder=4)
        for year, n in counts[counts >= 5].items():
            note(ax, f"{n}", (year, n), dy=3, t=t)
        yellow, red = ((counts >= 5) & (counts < 10)).sum(), (counts >= 10).sum()
        text = f"{yellow} years in the yellow zone, {red if red else 'none'} in the red zone"
        panel_title(ax, t, name, text)
        ax.set_xlim(counts.index[0] - 0.7, counts.index[-1] + 0.7)
        ax.set_xticks([year for year in counts.index if year % 5 == 0])
        ax.set_ylim(0, 1.12 * max(exceptions.to_numpy().max(), 10))
        ax.yaxis.set_major_locator(plt.MultipleLocator(5))
    axes[1].tick_params(labelleft=False)
    names = ("Green zone: up to 4", f"Yellow zone: 5{DASH}9", "Red zone: 10 or more")
    key = [fill_key(name, color, edgecolor="none") for name, (_, color) in zip(names, zones)]
    plain, filtered = (exceptions[name] for name in exceptions)
    compose(
        fig,
        axes,
        t,
        f"Filtering volatility keeps the VaR model out of the red zone, even in {plain.idxmax()}"
        if (filtered < 10).all() and (plain >= 10).any()
        else "Exceptions of the one-day 99% VaR by year",
        "Days in each year when a book of USD, GBP, JPY and CHF against the euro lost more than "
        "its one-day 99% VaR,\n"
        "with the zones of the Basel traffic-light test",
        d.source("Source: ECB euro reference rates and AAA yield curve"),
        key=[*key, line_key(f"Expected: {expected}", t["ink2"], 1.0, ls=DOTTED)],
        wspace=0.35,
    )
    return fig


# --------------------------------------------------------------------------- yield curve and bank


def yield_forecasts(t: dict, d: Inputs):
    """Errors of the forecasts of the yield curve relative to no change, in two regimes."""
    yields = zero_curves(d.svensson, MATURITIES)
    options = {"refit_every": 12, "common_h": True}  # of the state-space model
    errors, _ = forecasting.compare_models(yields, FIRST_ORIGIN, (HORIZON,), **options)
    ratios = forecasting.relative_rmse(errors, REGIMES).xs(HORIZON, level="horizon")
    names = {
        "DNS AR(1), direct": "Nelson-Siegel, direct AR(1)",
        "DNS VAR(1)": "Nelson-Siegel, VAR(1)",
        "DNS state space": "Nelson-Siegel, state space",
    }
    low, high = 0.93 * ratios.min(axis=None), 1.08 * ratios.max(axis=None)
    notes = ("Negative rates", "Tightening and easing")
    fig, axes = canvas(5.0, 2)
    for ax, regime, text in zip(axes, REGIMES, notes):
        ax.axhspan(low, 1.0, color=t["neutral"], lw=0, zorder=0)
        ax.axhline(1.0, color=t["ink2"], lw=1.1, ls=DOTTED, zorder=2)
        for color, name in zip(t["series"], names):
            mark = {"marker": "o", "ms": 5.5, "mec": t["surface"], "mew": 1.2}
            ax.plot(ratios.loc[(regime, name)], color=color, lw=2.2, zorder=3, **mark)
        error_axes(ax, [0.25, 1, 2, 5, 10, 30], ["3m", "1y", "2y", "5y", "10y", "30y"])
        ax.set_ylim(low, high)
        panel_title(ax, t, regime.replace("-", DASH), text)
    axes[1].tick_params(labelleft=False)
    style = {"ha": "left", "color": t["muted"]}
    note(axes[0], "Better than no change", (0.25, 1.0), dy=-7, t=t, **style)
    key = [
        line_key(name, c, 2.2, marker="o", ms=5.5) for c, name in zip(t["series"], names.values())
    ]
    compose(
        fig,
        axes,
        t,
        f"Nelson-Siegel forecasts beat no change only in the 2022{DASH}2025 rate cycle",
        "Root mean squared error of 12-month-ahead forecasts of euro area zero rates, by maturity, "
        "relative to assuming no change\n(out of sample, logarithmic scale)",
        d.source(f"{CURVE}; month-end rates, recursive estimation"),
        key=[*key, line_key("No change", t["ink2"], 1.1, ls=DOTTED)],
        wspace=0.35,
    )
    return fig


def irrbb_hedging(t: dict, d: Inputs):
    """Change in the economic value of the bank with different hedges, % of Tier 1."""
    zero_rate = SvenssonCurve.from_series(d.svensson.iloc[-1]).zero_rate
    monthly = d.svensson.resample("ME").last().dropna()
    book = banking_book.BankBook()
    both = {"allow_receive": True}
    designs = {
        ("Pay-fixed swaps", "fitted to the scenarios"): {},
        ("Pay or receive", "fitted to the scenarios"): {**both, "penalty": 1e-4},
        ("Pay or receive", "fitted to history too"): {**both, "penalty": 1e-2, "history": monthly},
    }
    swaps = {("Unhedged", "No swaps"): []}
    for name, options in designs.items():
        swaps[name] = banking_book.minimax_hedge(book, zero_rate, **options).swaps
    results = {
        name: banking_book.evaluate_hedge(book, zero_rate, s, monthly) for name, s in swaps.items()
    }
    table = pd.DataFrame({name: hedge.eve for name, hedge in results.items()})
    table.loc["worst year in history"] = {name: h.historical.min() for name, h in results.items()}
    table *= 100 / book.tier1
    limit = -100 * banking_book.EVE_OUTLIER_THRESHOLD
    within, breach = t["series"][0], t["negative"]
    low, high = table.min(axis=None), table.max(axis=None)
    rows = np.r_[np.arange(len(table) - 1, 0, -1), -0.4]  # the past is set apart from the scenarios
    labels = [scenario[0].upper() + scenario[1:] for scenario in table.index]
    fig, axes = canvas(5.2, table.shape[1])
    for ax, (name, values) in zip(axes, table.items()):
        colors = [breach if v < limit else within for v in values]
        ax.barh(rows, values, 0.62, color=colors, zorder=3)
        ax.axvline(0, color=t["axis"], lw=0.9, zorder=4)
        ax.axvline(limit, color=t["ink2"], lw=1.0, ls=DOTTED, zorder=2)
        for row, v in zip(rows, values):
            box = {"facecolor": t["surface"], "edgecolor": "none", "pad": 0.8}
            note(ax, signed(v, 0), (v, row), dx=4 if v >= 0 else -4, t=t, zorder=5, bbox=box)
        ax.set_xlim(low - 0.24 * (high - low), high + 0.17 * (high - low))
        ax.set_ylim(rows.min() - 0.55, rows.max() + 0.55)
        ax.set_yticks(rows, labels)
        ax.tick_params(labelbottom=False, labelleft=ax is axes[0])  # every bar carries its value
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        panel_title(ax, t, *name)
    robust = (table.iloc[:, -1] >= limit).all() and (table.iloc[:, :-1] < limit).any().all()
    day = d.svensson.index[-1]
    compose(
        fig,
        axes,
        t,
        "Only the hedge fitted to history as well keeps every loss within the limit"
        if robust
        else "Interest rate risk under supervisory and historical scenarios",
        "Change in the economic value of equity of a stylised euro area bank, % of Tier 1 capital, "
        "in the six Basel Committee\n"
        f"scenarios and in the worst 12-month move of the curve since 2004 (curve of {day.day} "
        f"{day:%B %Y})",
        d.source(f"{CURVE}; swap hedges from minimax linear programmes"),
        key=[
            fill_key("Within the limit", within, edgecolor="none"),
            fill_key("Beyond the limit", breach, edgecolor="none"),
            line_key(f"Supervisory limit: a loss of {-limit:.0f}%", t["ink2"], 1.0, ls=DOTTED),
        ],
        wspace=0.22,
    )
    return fig


FIGURES = {
    figure.__name__: figure
    for figure in (hedging_pnl, hedging_frontier, var_exceptions, yield_forecasts, irrbb_hedging)
}


def main(argv=None) -> None:
    folder = data.repository_root() / "docs" / "figures"
    parser = argparse.ArgumentParser(
        description="Draw the README figures (light and dark variants)."
    )
    parser.add_argument("--out", type=Path, default=folder)
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), help="draw only these figures")
    parser.add_argument("--synthetic", action="store_true", help="use random data, offline")
    args = parser.parse_args(argv)
    plt.switch_backend("Agg")
    inputs = Inputs(official=not args.synthetic)
    for name in args.only or FIGURES:
        for path in render(FIGURES[name], name, args.out, inputs):
            print(path)


if __name__ == "__main__":
    main()
