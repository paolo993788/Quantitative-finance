"""Results of the Python package that fx_garch_var_r.ipynb compares with R, as JSON."""

import json

import numpy as np

from quant_engine import data
from quant_engine.risk import backtesting, garch, measures

END = "2025-12-31"
eurusd = data.fx_rates(("USD",), end=END)["USD"].dropna()
returns = 100 * np.log(eurusd).diff().dropna()
fit = garch.fit(returns, "gjr", "t")
variance = garch.conditional_variance(returns, fit.params, "gjr", "t")[:-1]

rates = data.fx_rates(start="1999-01-04", end=END).dropna()
book = measures.currency_returns(rates)["portfolio"]
var = measures.rolling_var_es(book, 500, 0.01)["var"].shift(1).dropna()
hits = -book[var.index] > var
tests = {
    "kupiec": backtesting.kupiec_pof(hits, 0.01),
    "christoffersen": backtesting.christoffersen_independence(hits),
}

print(
    json.dumps({
        "n": len(returns),
        "params": fit.params,
        "persistence": fit.persistence,
        "loglik": fit.loglik,
        "sigma": np.sqrt(variance).tolist(),
        "var": var.tolist(),
        **{name: {k: float(v) for k, v in test.items()} for name, test in tests.items()},
    })
)
