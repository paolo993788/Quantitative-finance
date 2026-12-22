"""Figures shown in the README, computed with the same data, models and seeds as the notebooks.

Run from the repository root (official data are downloaded and cached on first use):

    python -m quant_engine.readme_figures              # writes docs/figures/*-light.png and *-dark.png
    python -m quant_engine.readme_figures --synthetic  # offline check on simulated rates

Each figure is saved in a light and a dark variant; the README selects one with <picture>.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from . import banking_book, curves, data, garch, hedging, risk, synthetic
from . import term_structure as ts
from .figstyle import (DASH, DOTTED, axis_titles, blend, canvas, compose, number, number_axis, panel_title, render,
                       signed)

# Settings shared with the notebooks (FX option desk case study and FX risk notebook).
VALUATION_DATE, NOTIONAL_EUR, TENOR_DAYS, COST_RATE = "2025-12-31", 10_000_000, 126, 0.5e-4
ASSUMED_RATES, SEED = {"EUR": 0.020, "USD": 0.040}, 20251231
START, END, CURRENCIES, WINDOW, REFIT_EVERY, VAR_ALPHA = "1999-01-04", "2025-12-31", ("USD", "GBP", "JPY", "CHF"), 1000, 20, 0.01
EXPECTED_EXCEPTIONS = 2.5   # 1% of 250 trading days
# Settings shared with the yield-curve and IRRBB notebook.
YC_START, YC_END = "2004-09-01", "2025-12-31"
MATURITIES = np.array([0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30])
FIRST_ORIGIN, HORIZON = "2014-12-31", 12
REGIMES = {"2015-2021: negative rates": ("2015-01-01", "2021-12-31"),
           "2022-2025: tightening and easing": ("2022-01-01", "2025-12-31")}
EVE_LABELS = {"worst historical year": "Worst year in history"}


def _rates(official, T):
    if not official:
        return ASSUMED_RATES["EUR"], ASSUMED_RATES["USD"]
    try:
        sv = data.load_ecb_svensson_parameters("2025-12-01", VALUATION_DATE)
        r_eur = float(curves.SvenssonCurve.from_series(sv.iloc[-1]).zero_rate(T))
    except Exception:
        r_eur = ASSUMED_RATES["EUR"]
    try:
        r_usd = float(np.log1p(data.load_fred("DTB3", end=VALUATION_DATE).iloc[-1] / 100.0))
    except Exception:
        r_usd = ASSUMED_RATES["USD"]
    return r_eur, r_usd


def load(official=True, n_paths=200_000) -> dict:
    T = TENOR_DAYS / 252
    fx = (data.load_ecb_fx_rates(("USD",), end=VALUATION_DATE)["USD"].dropna() if official
          else synthetic.fx_rates(end=VALUATION_DATE)["USD"])
    r_eur, r_usd = _rates(official, T)
    spot = float(fx.iloc[-1])
    strike = spot * np.exp((r_usd - r_eur) * T)
    returns = 100 * np.log(fx).diff().dropna()
    fit = garch.fit(returns, "gjr", "t")
    p = fit.params
    s2 = garch.conditional_variance(returns, p, "gjr", "t")
    var_next, phi = float(s2[-1]), fit.persistence
    uncond = p["omega"] / (1 - phi)
    h = np.arange(1, TENOR_DAYS + 1)
    fair_vol = float(np.sqrt((uncond + phi ** (h - 1) * (var_next - uncond)).mean() * 252) / 100)
    z = (returns.to_numpy() - p["mu"]) / np.sqrt(s2[:-1])
    kappa = np.log(2) / (fit.half_life / 252)
    theta = uncond * 252 / 1e4
    vol_of_var = float(np.sqrt(2 * kappa * (s2 * 252 / 1e4).var() / theta))
    heston_params = (var_next * 252 / 1e4, kappa, theta, vol_of_var, 0.0)
    garch_params = (100 * (r_usd - r_eur) / 252, p["omega"], p["alpha"], p["gamma"], p["beta"], var_next)
    common = dict(S0=spot, K=strike, T=T, r_dom=r_usd, r_for=r_eur, sigma_price=fair_vol, sigma_hedge=fair_vol,
                  n_steps=TENOR_DAYS, rebalance_every=1, cost_rate=COST_RATE, mu=r_usd - r_eur, n_paths=n_paths, seed=SEED)
    scale = NOTIONAL_EUR / spot
    runs = {"Constant volatility (GBM)": hedging.simulate(**common, dynamics="gbm", sigma=fair_vol),
            "Stochastic volatility (Heston)": hedging.simulate(**common, dynamics="heston", heston=heston_params),
            "GARCH with historical shocks (FHS)": hedging.simulate(**common, dynamics="garch_fhs", garch=garch_params, residuals=z)}
    out = {"pnl": {k: v["pnl"] * scale for k, v in runs.items()}}
    frontier = {}
    for label, k in {"daily": 1, "every 2 days": 2, "weekly": 5, "every 2 weeks": 10, "monthly": 21}.items():
        o = hedging.simulate(**{**common, "rebalance_every": k}, dynamics="garch_fhs", garch=garch_params, residuals=z)
        frontier[label] = {"std": o["pnl"].std() * scale, "cost": o["costs"].mean() * scale}
    out["frontier"] = pd.DataFrame(frontier).T

    rates = (data.load_ecb_fx_rates(CURRENCIES, start=START, end=END) if official else synthetic.fx_rates(START, END)).dropna()
    port = 100.0 * np.log1p((rates.shift(1) / rates - 1.0).mean(axis=1)).dropna()
    gjr = garch.rolling_forecast(port, WINDOW, REFIT_EVERY, "gjr", "t", alphas=(VAR_ALPHA, 0.025))
    idx = gjr.index
    var = pd.DataFrame({"Historical simulation (500 days)": risk.historical_var_es(port, 500, VAR_ALPHA).reindex(idx)["var"],
                        "Filtered historical simulation (GJR-GARCH)": gjr[f"fhs_var_{VAR_ALPHA:g}"]}, index=idx)
    hits = (-port.reindex(idx).to_numpy()[:, None] > var.to_numpy()).astype(int)
    out["exceptions"] = pd.DataFrame(hits, index=idx, columns=var.columns).groupby(idx.year).sum()
    out["source"] = ("Source: ECB euro reference rates and AAA yield curve; US Treasury bill (FRED DTB3)" if official
                     else "Simulated rates, not market data")
    return out


def load_rates(official=True) -> dict:
    svensson = (data.load_ecb_svensson_parameters(YC_START, YC_END) if official
                else synthetic.svensson_history(YC_START, YC_END))
    monthly = svensson.resample("ME").last().dropna()
    Y = ts.zero_curves(svensson, MATURITIES)
    fc = ts.recursive_forecasts(Y, FIRST_ORIGIN, (HORIZON,))[HORIZON]
    kfc = ts.recursive_kalman_forecasts(Y, FIRST_ORIGIN, (HORIZON,), refit_every=12, common_h=True)[HORIZON]
    errors = {"Nelson-Siegel, direct AR(1)": fc["DNS AR(1), direct"], "Nelson-Siegel, VAR(1)": fc["DNS VAR(1)"],
              "Nelson-Siegel, state space": kfc.loc[fc["random walk"].index]}
    ratios = {}
    for regime, (a, b) in REGIMES.items():
        rw = np.sqrt((fc["random walk"].loc[a:b] ** 2).mean())
        ratios[regime] = pd.DataFrame({k: np.sqrt((e.loc[a:b] ** 2).mean()) / rw for k, e in errors.items()})

    zero = curves.SvenssonCurve.from_series(svensson.iloc[-1]).zero_rate
    book = banking_book.BankBook()
    designs = {"Pay-fixed swaps, fitted to the scenarios": dict(),
               "Pay or receive, fitted to the scenarios": dict(allow_receive=True, penalty=1e-4),
               "Pay or receive, fitted to history too": dict(allow_receive=True, penalty=1e-2, svensson_monthly=monthly)}
    eve = {"Unhedged": book.delta_eve(zero)}
    hist = {"Unhedged": book.historical_eve_changes(zero, monthly)}
    for name, kw in designs.items():
        res = banking_book.minimax_hedge(book, zero, (2, 5, 10, 20), **kw)
        eve[name] = res["eve"]
        hist[name] = res.get("historical", book.historical_eve_changes(zero, monthly, swaps=res["swaps"]))
    table = pd.DataFrame(eve)
    table.loc["worst historical year"] = pd.Series({k: v.min() for k, v in hist.items()})
    source = ("Source: ECB euro area yield curve (AAA), Svensson parameters" if official
              else "Simulated yield curves, not market data")
    return {"ratios": ratios, "eve": 100 * table / book.tier1, "source": source,
            "base_date": svensson.index[-1]}


def _density(sample, grid, bandwidth):
    """Density of a large sample on a regular grid: histogram smoothed with a normal kernel."""
    step = grid[1] - grid[0]
    counts, _ = np.histogram(sample, bins=np.r_[grid - step / 2, grid[-1] + step / 2])
    kernel = np.exp(-0.5 * (np.arange(-4 * bandwidth, 4 * bandwidth + step, step) / bandwidth) ** 2)
    return np.convolve(counts, kernel / kernel.sum(), mode="same") / (len(sample) * step)


def hedging_pnl(t, d):
    fig, ax = canvas(5.4)
    grid = np.arange(-300.0, 151.0)
    pnl = {name: values / 1e3 for name, values in d["pnl"].items()}
    density = {name: _density(values, grid, 2.5) for name, values in pnl.items()}
    es = {name: hedging.pnl_summary(values)["ES 97.5%"] for name, values in pnl.items()}
    top = max(v.max() for v in density.values())
    base = {name: 1.12 * top * k for k, name in enumerate(reversed(density))}     # first model in the top row
    for (name, y), color in zip(density.items(), t["series"]):
        y0 = base[name]
        shown = y > 0.004 * top                                                   # beyond, the curve is the baseline
        ax.fill_between(grid[shown], y0, y0 + y[shown], color=blend(color, t["surface"], t["band"][1]), lw=0, zorder=2)
        ax.plot(grid[shown], y0 + y[shown], color=color, lw=2.0, zorder=3)
        ax.axhline(y0, color=t["axis"], lw=0.8, zorder=1)
        ax.plot([-es[name]], [y0], "o", ms=9, color=color, mec=t["surface"], mew=1.8, zorder=6, clip_on=False)
        ax.annotate(f"ES {number(-es[name])}", (-es[name], y0), xytext=(0, 10), textcoords="offset points", ha="center",
                    va="bottom", fontsize=10.5, weight="bold", color=t["ink"])
    ax.axvline(0, color=t["axis"], lw=0.9, ls=DOTTED, zorder=1)
    ax.set_xlim(-190, 90)
    ax.set_ylim(-0.02 * top, 1.12 * top * len(density))
    ax.set_yticks(list(base.values()), [name.replace(" (", "\n(") for name in base], va="bottom", linespacing=1.3)
    ax.grid(axis="y", visible=False)
    ax.grid(axis="x", visible=True)
    ax.spines["bottom"].set_visible(False)
    number_axis(ax, "x")
    first, *_, last = es
    compose(fig, ax, t, f"Constant volatility understates the tail risk of the hedge by a factor of {es[last] / es[first]:.0f}",
            "P&L of a six-month EUR call on EUR 10 million, sold to an exporter and delta-hedged daily, EUR thousand. The dot marks\n"
            "the expected shortfall (ES), the mean of the worst 2.5% of 200,000 simulated paths",
            d["source"] + "; same premium and random seed (20251231) for the three models")
    return fig


def hedging_frontier(t, d):
    f = d["frontier"] / 1e3
    fig, ax = canvas(5.0)
    color = t["series"][0]
    ax.plot(f["std"], f["cost"], color=color, lw=2.2, zorder=3)
    ax.plot(f["std"], f["cost"], "o", ms=9, color=color, mec=t["surface"], mew=2, zorder=4, ls="none")
    for label, row in f.iterrows():
        ax.annotate(f"risk {row['std']:.0f}, cost {row['cost']:.1f}", (row["std"], row["cost"]), xytext=(5, 8),
                    textcoords="offset points", fontsize=9, color=t["ink2"], ha="left", va="bottom")
        ax.annotate(label[0].upper() + label[1:], (row["std"], row["cost"]), xytext=(5, 21), textcoords="offset points",
                    fontsize=10, weight="bold", color=t["ink"], ha="left", va="bottom")
    ax.grid(axis="x", visible=True)
    ax.set_xlim(5 * np.floor(f["std"].min() / 5) - 1, f["std"].max() + 7)
    ax.set_ylim(0, 1.25 * f["cost"].max())
    number_axis(ax)
    axis_titles(ax, t, "Standard deviation of the hedged P&L, EUR thousand", "Expected transaction costs, EUR thousand")
    cut = 1 - f.loc["daily", "std"] / f.loc["monthly", "std"]
    extra = 100 * round(10 * (f.loc["daily", "cost"] - f.loc["monthly", "cost"]))
    compose(fig, ax, t, f"Hedging daily, not monthly, cuts risk by {cut:.0%} for EUR {extra:,.0f} more in costs",
            "The option of the previous chart under GARCH dynamics with historical shocks, by rebalancing frequency (same random paths)",
            d["source"])
    return fig


def var_exceptions(t, d):
    ex = d["exceptions"]
    zones = [(5, t["series"][0]), (10, t["series"][3]), (np.inf, t["negative"])]
    fig, axes = canvas(4.9, 2)
    for ax, (name, counts) in zip(axes, ex.items()):
        ax.bar(counts.index, counts, 0.74, color=[next(c for limit, c in zones if n < limit) for n in counts], zorder=3)
        ax.axhline(EXPECTED_EXCEPTIONS, color=t["ink2"], lw=1.0, ls=DOTTED, zorder=4)
        for year, n in counts[counts >= 5].items():
            ax.annotate(f"{n}", (year, n), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9,
                        color=t["ink2"])
        yellow, red = int(((counts >= 5) & (counts < 10)).sum()), int((counts >= 10).sum())
        panel_title(ax, t, name, f"{yellow} years in the yellow zone, {red if red else 'none'} in the red zone")
        ax.set_xlim(counts.index[0] - 0.7, counts.index[-1] + 0.7)
        ax.set_xticks([y for y in counts.index if y % 5 == 0])
        ax.set_ylim(0, 1.12 * max(ex.to_numpy().max(), 10))
        ax.yaxis.set_major_locator(plt.MultipleLocator(5))
    axes[1].tick_params(labelleft=False)
    key = [Patch(facecolor=c, edgecolor="none", label=label) for (_, c), label in
           zip(zones, ("Green zone: up to 4", f"Yellow zone: 5{DASH}9", "Red zone: 10 or more"))]
    key.append(Line2D([], [], color=t["ink2"], lw=1.0, ls=DOTTED, label=f"Expected: {EXPECTED_EXCEPTIONS}"))
    plain, filtered = ex.iloc[:, 0], ex.iloc[:, 1]
    title = (f"Filtering volatility keeps the VaR model out of the red zone, even in {plain.idxmax()}"
             if (filtered < 10).all() and (plain >= 10).any() else "Exceptions of the one-day 99% VaR by year")
    compose(fig, axes, t, title,
            "Days in each year when a book of USD, GBP, JPY and CHF against the euro lost more than its one-day 99% VaR,\n"
            "with the zones of the Basel traffic-light test", d["source"].split(";")[0], key=key, wspace=0.35)
    return fig


def yield_forecasts(t, d):
    fig, axes = canvas(5.0, 2)
    names = list(next(iter(d["ratios"].values())).columns)
    tables = d["ratios"].values()
    lo, hi = 0.93 * min(x.to_numpy().min() for x in tables), 1.08 * max(x.to_numpy().max() for x in tables)
    for ax, (regime, table) in zip(axes, d["ratios"].items()):
        ax.axhspan(lo, 1.0, color=t["neutral"], lw=0, zorder=0)
        ax.axhline(1.0, color=t["ink2"], lw=1.1, ls=DOTTED, zorder=2)
        for color, name in zip(t["series"], names):
            ax.plot(table.index, table[name], color=color, lw=2.2, marker="o", ms=5.5, mec=t["surface"], mew=1.2, zorder=3)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks([0.25, 1, 2, 5, 10, 30], ["3m", "1y", "2y", "5y", "10y", "30y"])
        ax.set_yticks([0.75, 1, 1.5, 2, 3, 4, 6], ["0.75", "1", "1.5", "2", "3", "4", "6"])
        ax.minorticks_off()
        ax.set_ylim(lo, hi)
        years, description = regime.split(": ")
        panel_title(ax, t, years.replace("-", DASH), description[0].upper() + description[1:])
    axes[1].tick_params(labelleft=False)
    axes[0].annotate("Better than no change", (0.25, 1.0), xytext=(0, -7), textcoords="offset points", ha="left", va="top",
                     fontsize=9, color=t["muted"])
    key = [Line2D([], [], color=c, lw=2.2, marker="o", ms=5.5, label=n) for c, n in zip(t["series"], names)]
    key.append(Line2D([], [], color=t["ink2"], lw=1.1, ls=DOTTED, label="No change"))
    compose(fig, axes, t, f"Nelson-Siegel forecasts beat no change only in the 2022{DASH}2025 rate cycle",
            "Root mean squared error of 12-month-ahead forecasts of euro area zero rates, by maturity, relative to assuming no change\n"
            "(out of sample, logarithmic scale)",
            d["source"] + "; month-end rates, recursive estimation", key=key, wspace=0.35)
    return fig


def irrbb_hedging(t, d):
    table = d["eve"]
    limit = -100 * banking_book.EVE_OUTLIER_THRESHOLD
    fig, axes = canvas(5.2, table.shape[1])
    rows = np.r_[np.arange(len(table) - 1, 0, -1), -0.4]                          # the historical year is set apart
    within, breach = t["series"][0], t["negative"]
    lo, hi = table.to_numpy().min(), table.to_numpy().max()
    for ax, (name, values) in zip(axes, table.items()):
        ax.barh(rows, values, 0.62, color=[breach if v < limit else within for v in values], zorder=3)
        ax.axvline(0, color=t["axis"], lw=0.9, zorder=4)
        ax.axvline(limit, color=t["ink2"], lw=1.0, ls=DOTTED, zorder=2)
        for y, v in zip(rows, values):
            ax.annotate(signed(v, 0), (v, y), xytext=(4 if v >= 0 else -4, 0), textcoords="offset points",
                        ha="left" if v >= 0 else "right", va="center", fontsize=9, color=t["ink2"], zorder=5,
                        bbox=dict(facecolor=t["surface"], edgecolor="none", pad=0.8))
        ax.set_xlim(lo - 0.24 * (hi - lo), hi + 0.17 * (hi - lo))
        ax.set_ylim(rows.min() - 0.55, rows.max() + 0.55)
        ax.set_yticks(rows, [EVE_LABELS.get(s, s[0].upper() + s[1:]) for s in table.index])
        ax.tick_params(labelbottom=False, labelleft=ax is axes[0])                 # every bar carries its value
        ax.grid(False)
        ax.spines["bottom"].set_visible(False)
        hedge, _, fitted = name.partition(", ")
        panel_title(ax, t, hedge, fitted or "No swaps")
    key = [Patch(facecolor=within, edgecolor="none", label="Within the limit"),
           Patch(facecolor=breach, edgecolor="none", label="Beyond the limit"),
           Line2D([], [], color=t["ink2"], lw=1.0, ls=DOTTED, label=f"Supervisory limit: a loss of {-limit:.0f}%")]
    robust = (table.iloc[:, -1] >= limit).all() and not (table.iloc[:, :-1] >= limit).all().any()
    compose(fig, axes, t, "Only the hedge fitted to history as well keeps every loss within the limit" if robust else
            "Interest rate risk under supervisory and historical scenarios",
            "Change in the economic value of equity of a stylised euro area bank, % of Tier 1 capital, in the six Basel Committee\n"
            f"scenarios and in the worst 12-month move of the curve since 2004 (curve of {d['base_date']:%-d %B %Y})",
            d["source"] + "; swap hedges from minimax linear programmes", key=key, wspace=0.22)
    return fig


FIGURES = {"hedging_pnl": (hedging_pnl, "fx"), "hedging_frontier": (hedging_frontier, "fx"),
           "var_exceptions": (var_exceptions, "fx"), "yield_forecasts": (yield_forecasts, "rates"),
           "irrbb_hedging": (irrbb_hedging, "rates")}
LOADERS = {"fx": load, "rates": load_rates}


def main(argv=None):
    parser = argparse.ArgumentParser(description="Draw the README figures (light and dark variants).")
    parser.add_argument("--out", default=str(data.repository_root() / "docs" / "figures"))
    parser.add_argument("--synthetic", action="store_true", help="use simulated rates (offline)")
    parser.add_argument("--only", nargs="*", choices=list(FIGURES), help="draw only these figures")
    args = parser.parse_args(argv)
    plt.switch_backend("Agg")
    names = args.only or list(FIGURES)
    inputs = {key: LOADERS[key](official=not args.synthetic) for key in {FIGURES[n][1] for n in names}}
    for name in names:
        builder, key = FIGURES[name]
        for path in render(builder, name, Path(args.out), inputs[key]):
            print(path)


if __name__ == "__main__":
    main()
