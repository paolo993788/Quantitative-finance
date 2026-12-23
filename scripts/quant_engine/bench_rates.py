"""Timings of the vectorised interest rate functions, against one call for each value.

python scripts/quant_engine/bench_rates.py                 # random yield curves, offline
python scripts/quant_engine/bench_rates.py --official-eve  # yield curves of the ECB
"""

from __future__ import annotations

import argparse
from statistics import median
from timeit import repeat

import numpy as np

from quant_engine import data
from quant_engine.pricing.forward_options import shifted_black76_price
from quant_engine.pricing.sabr import SabrParameters, fit_sabr, sabr_implied_volatility
from quant_engine.rates import cashflows, irrbb
from quant_engine.rates.banking_book import BankBook
from quant_engine.rates.curves import SvenssonCurve

FORWARD, EXPIRY, SHIFT, ANNUITY = -0.004, 3.0, 0.025, 4.7
PARAMETERS = SabrParameters(alpha=0.034, beta=0.5, rho=-0.32, nu=0.65)


def milliseconds(function, number: int) -> float:
    """Median duration of a call over five series of `number` calls."""
    return 1e3 * median(repeat(function, number=number, repeat=5)) / number


def smile_and_prices() -> None:
    """20,000 prices on a shifted SABR smile, and a calibration to 13 quotes."""
    strikes = FORWARD + np.linspace(-0.012, 0.018, 20_000)
    quoted = FORWARD + np.linspace(-0.012, 0.018, 13)
    quotes = sabr_implied_volatility(FORWARD, quoted, EXPIRY, PARAMETERS, shift=SHIFT)

    def price(strike):
        volatility = sabr_implied_volatility(FORWARD, strike, EXPIRY, PARAMETERS, shift=SHIFT)
        options = {"shift": SHIFT, "pv_factor": ANNUITY}
        return shifted_black76_price(FORWARD, strike, EXPIRY, volatility, **options)

    def one_by_one():
        return [price(strike) for strike in strikes]

    def calibrate():
        return fit_sabr(FORWARD, quoted, EXPIRY, quotes, beta=PARAMETERS.beta, shift=SHIFT)

    np.testing.assert_allclose(price(strikes), one_by_one(), rtol=0, atol=1e-14)
    batch, scalar = milliseconds(lambda: price(strikes), 10), milliseconds(one_by_one, 1)
    print(f"{strikes.size:,} shifted SABR + Black-76 prices:", end=" ")
    print(f"batch {batch:.3f} ms, one call for each {scalar:.1f} ms")
    fit, duration = calibrate(), milliseconds(calibrate, 10)
    print(f"{len(quotes)} calibration quotes: {duration:.3f} ms, RMSE {fit.rmse:.3g}", end=", ")
    print(f"{fit.nfev} residual evaluations")


def historical_eve(official: bool) -> None:
    """Changes in the economic value of the bank with every past move of the curve over a year."""
    source = data if official else data.synthetic
    history = source.svensson_parameters("2004-09-01", "2025-12-31").resample("ME").last().dropna()
    curves = [SvenssonCurve.from_series(row) for _, row in history.iterrows()]
    book, swaps, zero_rate = BankBook(), [(25.0, 10), (-12.0, 5)], curves[-1].zero_rate

    def one_by_one():
        times, amounts = book.cashflows(zero_rate, swaps)(None)
        base = zero_rate(times)
        value = cashflows.present_value(times, amounts, base)
        rates = np.array([curve.zero_rate(times) for curve in curves])
        shocked = [irrbb.shocked_rates(times, base, shock) for shock in rates[12:] - rates[:-12]]
        return [cashflows.present_value(times, amounts, rate) - value for rate in shocked]

    def batch():
        return book.historical_eve_changes(zero_rate, history, months=12, swaps=swaps)

    expected, actual = np.array(one_by_one()), batch().to_numpy()
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-11)
    print(
        f"{actual.size} moves of the {'ECB' if official else 'synthetic'} curve in a year:", end=" "
    )
    print(f"batch {milliseconds(batch, 5):.3f} ms, one by one {milliseconds(one_by_one, 5):.3f} ms")
    print(f"Largest difference in the change of value: {np.abs(actual - expected).max():.3g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--official-eve", action="store_true", help="yield curves of the ECB")
    args = parser.parse_args()
    smile_and_prices()
    historical_eve(args.official_eve)


if __name__ == "__main__":
    main()
