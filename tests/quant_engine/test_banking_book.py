"""IRRBB case study book: consistency of the balance sheet, EVE decomposition, hedge
optimisation."""

import numpy as np
import pandas as pd
import pytest

from quant_engine.data import synthetic
from quant_engine.rates import banking_book as bb
from quant_engine.rates import cashflows, irrbb
from quant_engine.rates.curves import SvenssonCurve

ZERO = SvenssonCurve(2.6, -0.6, -1.2, 1.5, 1.8, 12.0).zero_rate


def flat_history(periods: int) -> pd.DataFrame:
    """Months with the same curve."""
    dates = pd.date_range("2020-01-31", periods=periods, freq="ME")
    return pd.DataFrame([synthetic.SVENSSON] * periods, index=dates, columns=synthetic.SVENSSON)


def monthly_history(start: str, end: str) -> pd.DataFrame:
    """Random curves at the end of every month."""
    return synthetic.svensson_parameters(start, end).resample("ME").last()


def test_balance_sheet_balances_and_floating_positions_are_at_par():
    book = bb.BankBook()
    sheet = book.balance_sheet()["amount"].groupby("side").sum()
    assert sheet["assets"] == pytest.approx(sheet["liabilities"])
    pos = book.positions(ZERO)
    for name in ("floating corporate loans", "central bank funding"):
        t, a = pos[name]
        assert abs(cashflows.present_value(t, a, ZERO(t))) == pytest.approx(
            book.floating_loans if name.startswith("floating") else book.central_bank_funding,
            rel=1e-12,
        )


def test_liabilities_have_negative_cash_flows():
    book = bb.BankBook()
    side = book.balance_sheet().reset_index("side")["side"]
    for name, (_, amounts) in book.positions(ZERO).items():
        assert (np.sign(amounts) == (1 if side[name] == "assets" else -1)).all(), name


def test_eve_by_position_adds_up_and_swaps_are_linear():
    book = bb.BankBook()
    total = book.delta_eve(ZERO)
    parts = book.delta_eve_by_position(ZERO)
    pd.testing.assert_series_equal(parts.sum().rename("change in EVE"), total, rtol=1e-10)
    one = book.delta_eve(ZERO, [(1.0, 10)]) - total
    hundred = book.delta_eve(ZERO, [(100.0, 10)]) - total
    np.testing.assert_allclose(hundred, 100 * one, rtol=1e-9)
    assert one["parallel up"] > 0 > one["parallel down"]


def test_prepayment_multipliers_change_mortgage_cash_flows():
    book = bb.BankBook()
    base = book.positions(ZERO, None)["fixed-rate mortgages"][1]
    down = book.positions(ZERO, "parallel down")["fixed-rate mortgages"][1]
    assert down[:12].sum() > base[:12].sum() and down.sum() < base.sum()


def test_minimax_hedge_is_consistent_and_respects_the_nii_limit():
    book = bb.BankBook()
    free = bb.minimax_hedge(book, ZERO)
    assert all(n >= 0 for n, _ in free.swaps)
    assert free.eve.min() > book.delta_eve(ZERO).min()
    signed = bb.minimax_hedge(book, ZERO, allow_receive=True)
    assert signed.eve.min() >= free.eve.min() - 1e-9  # a larger feasible set cannot do worse
    nii0 = book.delta_nii(ZERO)
    limit = -nii0.min() + 0.5
    tight = bb.minimax_hedge(book, ZERO, max_nii_loss=limit)
    assert tight.nii.min() >= -limit - 1e-6
    assert tight.eve.min() <= free.eve.min() + 1e-9
    lean = bb.minimax_hedge(book, ZERO, allow_receive=True, penalty=0.01)
    assert lean.gross_notional < 0.9 * signed.gross_notional


def test_minimax_hedge_with_historical_scenarios():
    book = bb.BankBook()
    frame = monthly_history("2015-01-01", "2020-12-31")
    hedge = bb.minimax_hedge(book, ZERO, history=frame, allow_receive=True, penalty=1e-3)
    worst = min(hedge.eve.min(), hedge.historical.min())
    unhedged = min(book.delta_eve(ZERO).min(), book.historical_eve_changes(ZERO, frame).min())
    assert worst > unhedged
    shocks_only = bb.minimax_hedge(book, ZERO, allow_receive=True, penalty=1e-3)
    past = bb.evaluate_hedge(book, ZERO, shocks_only.swaps, frame).historical
    assert worst > min(shocks_only.eve.min(), past.min())
    receiver = book.positions(ZERO, None, [(-10.0, 5)])
    assert "receiver swap 5y" in receiver


def test_historical_eve_changes_zero_for_a_constant_curve():
    book = bb.BankBook()
    frame = flat_history(15)
    out = book.historical_eve_changes(ZERO, frame, months=12)
    assert len(out) == 3 and np.allclose(out, 0.0)


def test_historical_eve_batches_match_rowwise_shocks_with_swaps_and_floor():
    book = bb.BankBook()
    frame = monthly_history("1995-01-01", "2025-12-31")
    frame.loc[frame.index[20], "BETA0"] -= 10.0
    months, swaps = 12, [(25.0, 10), (-12.0, 5)]
    t, amounts = book.cashflows(ZERO, swaps)(None)
    base = ZERO(t)
    pv0 = cashflows.present_value(t, amounts, base)
    floor = irrbb.eba_floor(t, base)
    rates = np.array([SvenssonCurve.from_series(row).zero_rate(t) for _, row in frame.iterrows()])
    shocked = base + (rates[months:] - rates[:-months])
    assert np.any(shocked < floor)
    expected = pd.Series(
        [cashflows.present_value(t, amounts, np.maximum(rate, floor)) - pv0 for rate in shocked],
        index=frame.index[months:],
        name="change in EVE",
    )
    actual = book.historical_eve_changes(ZERO, frame, months, swaps)
    pd.testing.assert_series_equal(actual, expected, rtol=2e-13, atol=1e-11)


@pytest.mark.parametrize("periods", [0, 3])
def test_historical_eve_changes_returns_no_scenarios_without_enough_history(periods):
    book = bb.BankBook()
    frame = flat_history(periods)
    actual = book.historical_eve_changes(ZERO, frame)
    expected = pd.Series(index=frame.index[12:], name="change in EVE", dtype=float)
    pd.testing.assert_series_equal(actual, expected)


def test_historical_eve_changes_requires_a_positive_lag():
    book = bb.BankBook()
    frame = flat_history(15)
    with pytest.raises(ValueError, match="months must be a positive number of observations"):
        book.historical_eve_changes(ZERO, frame, months=0)


def test_evaluated_hedge_adds_up_the_swaps():
    book, history = bb.BankBook(), monthly_history("2015-01-01", "2020-12-31")
    swaps = [(30.0, 5), (-10.0, 20)]
    hedge = bb.evaluate_hedge(book, ZERO, swaps, history)
    assert hedge.notionals.to_dict() == {"5y": 30.0, "20y": -10.0} and hedge.gross_notional == 40.0
    pd.testing.assert_series_equal(hedge.eve, book.delta_eve(ZERO, swaps))
    pd.testing.assert_series_equal(hedge.nii, book.delta_nii(ZERO, swaps))
    expected = book.historical_eve_changes(ZERO, history, swaps=swaps)
    pd.testing.assert_series_equal(hedge.historical, expected)
    assert bb.evaluate_hedge(book, ZERO, swaps).historical is None


def test_income_falls_with_the_repricing_gap():
    book = bb.BankBook()
    times, notionals = book.repricing()
    assert notionals.sum() == pytest.approx(60 + 300 + 350 - 70 - 550)
    swapped = book.repricing(None, [(25.0, 10)])
    assert swapped[0][-1] == book.reset and swapped[1][-1] == 25.0
    assert swapped[1][:-1].tolist() == notionals.tolist()
    up = book.delta_nii(ZERO)["parallel up"]
    inside = times < 1.0
    expected = np.sum(notionals[inside] * 0.02 * (1.0 - times[inside]))
    _, _, principal = cashflows.mortgages(350.0, 0.034, 25.0, 0.05 * 0.8)  # slower prepayments
    _, _, base = cashflows.mortgages(350.0, 0.034, 25.0, 0.05)
    expected += np.sum((principal - base)[:11] * 0.02 * (1.0 - np.arange(1, 12) / 12))
    assert up == pytest.approx(expected, rel=1e-10)
