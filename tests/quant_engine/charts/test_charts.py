"""Charts at the values of the data, and README figures: inside the canvas and all shown."""

import re
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from quant_engine import data
from quant_engine.charts import readme
from quant_engine.charts import yield_curve_dynamics_and_irrbb as yield_curve
from quant_engine.charts.elements import error_axes
from quant_engine.charts.style import THEMES, notebook_style, render

# --------------------------------------------------------------------------- notebooks


def test_title_on_negative_rates_names_the_longest_spell():
    dates = pd.date_range("2014-01-31", periods=8, freq="ME")
    rate = pd.Series([0.1, -0.1, 0.1, -0.1, -0.2, -0.3, 0.2, 0.3], index=dates)
    assert yield_curve._negative_rates(rate) == (
        "The 2-year euro rate was negative for 4 months, without a break from April 2014 to June "
        "2014"
    )
    title = yield_curve._negative_rates(rate + 1)
    assert title == "The 2-year rate was never negative: it ranged from 0.7% to 1.3%"


def test_title_on_the_forecasts_follows_the_data():
    notebook_style()
    names = ["period", "horizon", "model"]
    rows = {
        ("2015-2021 calm", 12, "a"): [1.2, 1.5],
        ("2015-2021 calm", 12, "b"): [1.1, 1.3],
        ("2022-2025 cycle", 12, "a"): [0.9, 1.4],
        ("2022-2025 cycle", 12, "b"): [1.1, 1.3],
    }
    ratios = pd.DataFrame(rows, index=[1.0, 10.0]).T.rename_axis(names)
    title = yield_curve.forecast_regimes(ratios, 12).texts[0].get_text().replace("\n", " ")
    assert title.endswith("lost to no change in 2015-2021 and beat it in 2022-2025")
    title = yield_curve.forecast_regimes(ratios + 1, 12).texts[0].get_text().replace("\n", " ")
    assert title.endswith("lost to no change in 2015-2021 and in 2022-2025")


def test_opposite_scenarios_share_a_colour():
    styles = yield_curve.SCENARIOS
    for up, down in (("parallel up", "parallel down"), ("short rates up", "short rates down")):
        assert styles[up][0] == styles[down][0] and (styles[up][1], styles[down][1]) == ("-", "--")
    assert len({color for color, _ in styles.values()}) == 3


def test_axes_of_the_errors_are_logarithmic():
    _, ax = plt.subplots()
    error_axes(ax, [0.25, 1, 10], ["3m", "1y", "10y"])
    assert (ax.get_xscale(), ax.get_yscale()) == ("log", "log")
    assert [label.get_text() for label in ax.get_xticklabels()] == ["3m", "1y", "10y"]
    assert ax.get_yticklabels()[0].get_text() == "0.75"


def test_smoothed_density_keeps_mass_and_mean():
    sample = np.random.default_rng(0).normal(10.0, 20.0, 50_000)
    grid = np.arange(-300.0, 301.0)
    density = readme._density(sample, grid, 2.5)
    assert density.sum() == pytest.approx(1.0, abs=1e-6)
    assert density @ grid == pytest.approx(sample.mean(), abs=0.05)


# --------------------------------------------------------------------------- README figures


@pytest.fixture(scope="module")
def inputs():
    return readme.Inputs(official=False, n_paths=5_000)


@pytest.mark.parametrize("name", list(readme.FIGURES))
def test_readme_figures_fit_the_canvas_in_both_modes(name, inputs, tmp_path, monkeypatch):
    monkeypatch.setenv("RESEARCH_CHART_WIDTH_PX", "800")
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        paths = render(readme.FIGURES[name], name, tmp_path, inputs)
    assert [p.name for p in paths] == [f"{name}-{mode}.png" for mode in THEMES]


def test_the_readme_shows_every_figure_with_a_description():
    root = data.repository_root()
    text = (root / "README.md").read_text(encoding="utf-8")
    picture = (
        r'srcset="docs/figures/(\w+)-dark\.png">\s*'
        r'<img alt="[^"]{80,}" src="docs/figures/(\w+)-light\.png">'
    )
    shown = [dark for dark, light in re.findall(picture, text) if dark == light]
    assert sorted(shown) == sorted(readme.FIGURES)
    files = (root / "docs" / "figures").glob("*.png")
    assert {f.stem.rsplit("-", 1)[0] for f in files} == set(readme.FIGURES)
