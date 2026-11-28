"""Reproduce the rates batch and calibration timings from the repository root."""

from __future__ import annotations

import argparse
from statistics import median
from timeit import repeat

import numpy as np

from quant_engine import data, synthetic, term_structure
from quant_engine.banking_book import BankBook
from quant_engine.curves import SvenssonCurve
from quant_engine.forward_options import shifted_black76_price
from quant_engine.sabr import SabrParameters, fit_sabr, sabr_implied_volatility


def benchmark_eve(official: bool) -> None:
    start, end = "2004-09-01", "2025-12-31"
    if official:
        history = data.load_ecb_svensson_parameters(start, end)
    else:
        history = synthetic.svensson_history(start, end)
    monthly = history.resample("ME").last().dropna()
    curve = SvenssonCurve.from_series(monthly.iloc[-1])
    book, swaps, lag = BankBook(), [(25.0, 10), (-12.0, 5)], 12

    def rowwise():
        t, amounts = book.cashflows(curve.zero_rate, swaps)(None)
        base = curve.zero_rate(t)
        reference = term_structure.present_value(t, amounts, base)
        rates = np.array([SvenssonCurve.from_series(row).zero_rate(t) for _, row in monthly.iterrows()])
        shifts = rates[lag:] - rates[:-lag]
        return np.array([
            term_structure.present_value(t, amounts, np.maximum(base + shock, term_structure.eba_floor(t, base)))
            - reference
            for shock in shifts
        ])

    def batch():
        return book.historical_eve_changes(curve.zero_rate, monthly, months=lag, swaps=swaps).to_numpy()

    expected, actual = rowwise(), batch()
    np.testing.assert_allclose(actual, expected, rtol=2e-13, atol=1e-11)
    rowwise_ms = median(repeat(rowwise, number=5, repeat=5)) * 200
    batch_ms = median(repeat(batch, number=5, repeat=5)) * 200
    source = "ECB AAA curve" if official else "synthetic curve"
    print(f"{actual.size} twelve-month EVE shocks ({source}): rowwise {rowwise_ms:.3f} ms, batch {batch_ms:.3f} ms")
    print(f"Maximum absolute EVE difference: {np.max(np.abs(actual - expected)):.3g} in portfolio amount units")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-eve", action="store_true", help="use the ECB curve cache for the EVE benchmark")
    args = parser.parse_args()
    forward, expiry, shift = -0.004, 3.0, 0.025
    parameters = SabrParameters(0.034, 0.5, -0.32, 0.65)
    strikes = forward + np.linspace(-0.012, 0.018, 20_000)
    calibration_strikes = forward + np.linspace(-0.012, 0.018, 13)
    quotes = sabr_implied_volatility(forward, calibration_strikes, expiry, parameters, shift=shift)

    def batch():
        volatility = sabr_implied_volatility(forward, strikes, expiry, parameters, shift=shift)
        return shifted_black76_price(forward, strikes, expiry, volatility, shift=shift, pv_factor=4.7)

    def scalar():
        return [
            shifted_black76_price(
                forward, strike, expiry, sabr_implied_volatility(forward, strike, expiry, parameters, shift=shift),
                shift=shift, pv_factor=4.7,
            )
            for strike in strikes
        ]

    def calibrate():
        return fit_sabr(forward, calibration_strikes, expiry, quotes, beta=parameters.beta, shift=shift)

    np.testing.assert_allclose(batch(), scalar(), rtol=0, atol=1e-14)
    fit = calibrate()
    batch_ms = median(repeat(batch, number=10, repeat=5)) * 100
    scalar_ms = median(repeat(scalar, number=1, repeat=5)) * 1000
    fit_ms = median(repeat(calibrate, number=10, repeat=5)) * 100
    print(f"{strikes.size:,} shifted SABR + Black-76 PVs: batch {batch_ms:.3f} ms, scalar API loop {scalar_ms:.1f} ms")
    print(f"{len(quotes)} calibration quotes: {fit_ms:.3f} ms, RMSE {fit.rmse:.3g}, {fit.nfev} residual evaluations")
    benchmark_eve(args.official_eve)


if __name__ == "__main__":
    main()
