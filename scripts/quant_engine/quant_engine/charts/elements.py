"""Chart elements shared by several figures; `t` is a theme of `style.THEMES`."""

from __future__ import annotations

from .style import NOTEBOOK

RATIOS = [0.75, 1, 1.5, 2, 3, 4, 6]  # ticks of the errors relative to the forecast of no change


def zero_line(ax, level: float = 0.0, t: dict = NOTEBOOK) -> None:
    """Horizontal line at the level that separates gains from losses."""
    ax.axhline(level, color=t["axis"], lw=1.0)


def error_axes(ax, maturities, labels) -> None:
    """Logarithmic axes for the relative errors of the forecasts by maturity."""
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(maturities, labels)
    ax.set_yticks(RATIOS, [f"{ratio:g}" for ratio in RATIOS])
    ax.minorticks_off()
