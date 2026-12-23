"""The synthetic data can replace the official ones: same functions, same arguments."""

import inspect

import pytest

from quant_engine import data

LOADERS = [name for name in data.__all__ if hasattr(data.synthetic, name) and name.islower()]


def test_every_loader_of_the_notebooks_has_a_stand_in():
    official = {name for name in data.__all__ if callable(getattr(data, name))}
    assert official - set(LOADERS) == {"cache_dir", "repository_root"}


@pytest.mark.parametrize("name", LOADERS)
def test_a_stand_in_takes_the_same_arguments(name):
    official, synthetic = (
        inspect.signature(getattr(module, name)).parameters for module in (data, data.synthetic)
    )
    shared = {k: p.default for k, p in official.items() if k != "refresh"}
    assert shared == {k: p.default for k, p in list(synthetic.items())[: len(shared)]}
    assert all(p.default is not p.empty for p in list(synthetic.values())[len(shared) :])


def test_random_rates_are_positive_and_reproducible():
    rates = data.synthetic.fx_rates(("JPY", "USD"), "2024-01-01", "2024-12-31")
    assert list(rates) == ["JPY", "USD"] and (rates > 0).all(axis=None)
    assert rates.equals(data.synthetic.fx_rates(("JPY", "USD"), "2024-01-01", "2024-12-31"))
    curve = data.synthetic.svensson_parameters("2024-01-01", "2024-12-31")
    assert (
        list(curve) == data.SVENSSON_COLUMNS and curve.iloc[0].to_dict() == data.synthetic.SVENSSON
    )
