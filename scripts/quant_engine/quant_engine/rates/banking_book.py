"""Case study: stylised balance sheet of a euro area retail bank and its hedges.

Amounts are in EUR million and rates are decimals. The book follows the standardised framework of
the Basel Committee (BCBS, 2016) and the supervisory outlier tests of the EBA (EBA/RTS/2022/10):
economic value of equity (EVE) in six scenarios with the floor of EBA/GL/2022/14, and net interest
income (NII) over one year, with a constant balance sheet, in the two parallel scenarios.

Behavioural assumptions (stated, not estimated):

* fixed-rate mortgages prepay at a constant rate (CPR 5% a year), scaled in each scenario by the
  BCBS multipliers of `PREPAYMENTS`;
* deposits without maturity: 70% core, slotted evenly over 7 years (average maturity about 3.5
  years, within the BCBS cap of 5 years for retail transactional deposits), 30% overnight;
* floating-rate loans and central bank funding reprice every three months; equity and other assets
  have no cash flows that depend on the rates.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import optimize

from ..data import SVENSSON_COLUMNS
from . import cashflows, irrbb
from .curves import svensson_zero_rates

PREPAYMENTS = {  # scenario: multiplier of the prepayment rate
    None: 1.0,
    "parallel up": 0.8,
    "parallel down": 1.2,
    "steepener": 0.8,
    "flattener": 1.2,
    "short rates up": 1.0,
    "short rates down": 1.0,
}
OVERNIGHT = 1.0 / 365.0
EVE_OUTLIER_THRESHOLD = 0.15  # decline in EVE above 15% of Tier 1 capital
NII_OUTLIER_THRESHOLD = 0.05  # decline in NII above 5% of Tier 1 capital
TENORS = (2, 5, 10, 20)  # of the swaps, years

# --------------------------------------------------------------------------- the bank


@dataclass
class BankBook:
    """Balance sheet of the bank. A swap is a pair (notional, years), positive if it pays fixed."""

    cash: float = 60.0
    floating_loans: float = 300.0
    mortgages: float = 350.0
    mortgage_rate: float = 0.034
    mortgage_years: float = 25.0
    cpr: float = 0.05
    bonds: float = 200.0
    bond_coupon: float = 0.028
    bond_years: float = 8.0
    other_assets: float = 90.0
    deposits: float = 550.0
    core_share: float = 0.7
    core_years: float = 7.0
    term_deposits: float = 150.0
    term_rate: float = 0.022
    term_years: float = 2.0
    senior_bonds: float = 150.0
    senior_coupon: float = 0.031
    senior_years: float = 5.0
    central_bank_funding: float = 70.0
    tier1: float = 80.0
    reset: float = 0.25

    def balance_sheet(self) -> pd.DataFrame:
        """Amount of each item and assumption on its cash flows."""

        def bullet(years, coupon):
            return f"{years:.0f}y bullet, coupon {100 * coupon:.2f}%"

        mortgages = f"{self.mortgage_years:.0f}y annuities at {100 * self.mortgage_rate:.2f}%"
        assets = {
            "cash and reserves": (self.cash, "overnight"),
            "floating corporate loans": (self.floating_loans, "reprice every 3 months"),
            "fixed-rate mortgages": (self.mortgages, f"{mortgages}, CPR {100 * self.cpr:.0f}%"),
            "government bonds": (self.bonds, bullet(self.bond_years, self.bond_coupon)),
            "other assets": (self.other_assets, "no rate sensitivity"),
        }
        core = f"{100 * self.core_share:.0f}% core over {self.core_years:.0f}y, rest overnight"
        term = f"{self.term_years:.0f}y at {100 * self.term_rate:.2f}%"
        liabilities = {
            "non-maturity deposits": (self.deposits, core),
            "term deposits": (self.term_deposits, term),
            "senior bonds": (self.senior_bonds, bullet(self.senior_years, self.senior_coupon)),
            "central bank funding": (self.central_bank_funding, "reprice every 3 months"),
            "equity (Tier 1)": (self.tier1, "excluded from EVE"),
        }
        columns = ["amount", "cash-flow assumption"]
        sides = {"assets": assets, "liabilities": liabilities}
        tables = {side: pd.DataFrame(items, index=columns).T for side, items in sides.items()}
        return pd.concat(tables, names=["side", "item"]).astype({"amount": float})

    def _mortgages(self, scenario: str | None) -> tuple:
        """Times, cash flows and principal repaid by the mortgages in a scenario."""
        cpr = min(self.cpr * PREPAYMENTS[scenario], 1.0)
        return cashflows.mortgages(self.mortgages, self.mortgage_rate, self.mortgage_years, cpr)

    def positions(self, zero_rate, scenario: str | None = None, swaps=()) -> dict:
        """Times and cash flows of each position in a scenario, None for the base one.

        The amounts of the assets are positive, those of the liabilities negative.
        """
        accrual = np.exp(zero_rate(np.array([self.reset]))[0] * self.reset)  # worth par today
        next_reset, overnight = np.array([self.reset]), np.array([OVERNIGHT])
        deposits = cashflows.deposits(self.deposits, self.core_share, self.core_years)
        term = cashflows.bullet(self.term_deposits, self.term_rate, self.term_years)
        senior = cashflows.bullet(self.senior_bonds, self.senior_coupon, self.senior_years)
        out = {
            "cash and reserves": (overnight, np.array([self.cash])),
            "floating corporate loans": (next_reset, np.array([self.floating_loans * accrual])),
            "fixed-rate mortgages": self._mortgages(scenario)[:2],
            "government bonds": cashflows.bullet(self.bonds, self.bond_coupon, self.bond_years),
            "non-maturity deposits": (deposits[0], -deposits[1]),
            "term deposits": (term[0], -term[1]),
            "senior bonds": (senior[0], -senior[1]),
            "central bank funding": (next_reset, np.array([-self.central_bank_funding * accrual])),
        }
        for notional, years in swaps:
            if notional:
                rate = cashflows.par_swap_rate(zero_rate, years)
                name = f"{'payer' if notional > 0 else 'receiver'} swap {years:g}y"
                out[name] = cashflows.payer_swap(notional, rate, years, zero_rate, self.reset)
        return out

    def cashflows(self, zero_rate, swaps=(), names=None):
        """Function that returns the cash flows of the book, or of some positions, in a scenario."""

        def of(scenario):
            positions = self.positions(zero_rate, scenario, swaps)
            times, amounts = zip(*(positions[name] for name in (names or positions)))
            return np.concatenate(times), np.concatenate(amounts)

        return of

    # ----------------------------------------------------------------------- economic value

    def delta_eve(self, zero_rate, swaps=(), floor: bool = True) -> pd.Series:
        """Change in EVE in each scenario."""
        return irrbb.delta_eve(self.cashflows(zero_rate, swaps), zero_rate, floor)

    def delta_eve_by_position(self, zero_rate, swaps=()) -> pd.DataFrame:
        """Change in EVE due to each position, in each scenario."""
        names = self.positions(zero_rate, None, swaps)
        rows = {name: self.cashflows(zero_rate, swaps, [name]) for name in names}
        return pd.DataFrame({name: irrbb.delta_eve(row, zero_rate) for name, row in rows.items()}).T

    def historical_eve_changes(
        self, zero_rate, parameters: pd.DataFrame, months: int = 12, swaps=()
    ) -> pd.Series:
        """Change in EVE when the curve moves as in each period of `months` in its history.

        `parameters` has the Svensson parameters at the end of every month. The cash flows are those
        of the base case, and the floor applies.
        """
        if months < 1:
            raise ValueError("months must be a positive number of observations")
        t, amounts = self.cashflows(zero_rate, swaps)(None)
        base = np.asarray(zero_rate(t), dtype=float)
        value, floor = cashflows.present_value(t, amounts, base), irrbb.eba_floor(t, base)
        coefficients = parameters[SVENSSON_COLUMNS].to_numpy(dtype=float).T
        dates = parameters.index[months:]
        changes = np.empty(len(dates))
        batch = max(1, 65_536 // t.size)  # periods in the same matrix of rates, to bound its size
        for start in range(0, len(dates), batch):
            stop = min(start + batch, len(dates))
            earlier = svensson_zero_rates(t, *coefficients[:, start:stop, None])
            later = svensson_zero_rates(t, *coefficients[:, start + months : stop + months, None])
            rates = np.maximum(base + (later - earlier), floor)
            changes[start:stop] = np.sum(amounts * np.exp(-rates * t), axis=1) - value
        return pd.Series(changes, index=dates, name="change in EVE")

    # ----------------------------------------------------------------------- net interest income

    def repricing(self, scenario: str | None = None, swaps=()) -> tuple:
        """Times and notionals that reprice, assets positive.

        They are the overnight and floating positions, the principal repaid by mortgages and core
        deposits, reinvested or refinanced at the new rates, and the floating legs of the swaps.
        """
        mortgage_times, _, principal = self._mortgages(scenario)
        deposits = cashflows.deposits(self.deposits, self.core_share, self.core_years)
        floating = [self.cash, self.floating_loans, -self.central_bank_funding]
        notionals = [notional for notional, _ in swaps]  # received by a payer, paid by a receiver
        times = [OVERNIGHT, self.reset, self.reset], mortgage_times, deposits[0]
        amounts = floating, principal, -deposits[1]
        return (
            np.concatenate([*times, np.full(len(notionals), self.reset)]),
            np.concatenate([*amounts, notionals]),
        )

    def delta_nii(
        self, zero_rate, swaps=(), scenarios=("parallel up", "parallel down")
    ) -> pd.Series:
        """Change in NII over one year, with the floor of the EBA."""

        def shock(scenario):
            def change(t):
                base = np.asarray(zero_rate(np.maximum(t, OVERNIGHT)), dtype=float)
                return irrbb.shocked_rates(t, base, irrbb.bcbs_scenarios(t)[scenario]) - base

            return change

        changes = {s: irrbb.delta_nii(*self.repricing(s, swaps), shock(s)) for s in scenarios}
        return pd.Series(changes, name="change in NII")


# --------------------------------------------------------------------------- hedges


@dataclass(frozen=True)
class Hedge:
    """Swaps of a hedge and changes in EVE and NII of the hedged book."""

    swaps: list
    eve: pd.Series
    nii: pd.Series
    historical: pd.Series | None = None

    @property
    def notionals(self) -> pd.Series:
        """Notional by tenor, positive for swaps that pay fixed."""
        return pd.Series({f"{years}y": notional for notional, years in self.swaps}, name="notional")

    @property
    def gross_notional(self) -> float:
        """Sum of the notionals without their signs."""
        return float(self.notionals.abs().sum())


def minimax_hedge(
    book: BankBook,
    zero_rate,
    tenors=TENORS,
    history: pd.DataFrame | None = None,
    months: int = 12,
    allow_receive: bool = False,
    penalty: float = 0.0,
    max_nii_loss: float | None = None,
    max_notional: float = 600.0,
) -> Hedge:
    """Par swaps that maximise the worst change in EVE over a set of scenarios.

    The changes in EVE are linear in the notionals, so this is a linear programme. The scenarios are
    the six of the Basel Committee and, with the monthly Svensson parameters of `history`, every
    change of the curve over `months`. With `allow_receive` the swaps can also receive the fixed
    rate. `penalty` is subtracted from the objective for each unit of gross notional, to trade
    residual risk for simplicity; `max_nii_loss`, in EUR million, bounds the decline in NII in the
    parallel scenarios.
    """
    measures = [lambda swaps: book.delta_eve(zero_rate, swaps).to_numpy()]
    if history is not None:
        measures.append(
            lambda swaps: book.historical_eve_changes(zero_rate, history, months, swaps).to_numpy()
        )

    def effects(measure) -> tuple:
        """Change without swaps, and effect of a unit of each swap, paying and then receiving."""
        unhedged = measure(())
        units = np.column_stack([measure([(1.0, y)]) - unhedged for y in tenors])
        return unhedged, np.hstack([units, -units]) if allow_receive else units

    unhedged, units = (np.concatenate(parts) for parts in zip(*map(effects, measures)))
    # Variables: the notionals and the worst change w, with w <= unhedged + units @ notionals.
    A, b = np.c_[-units, np.ones(len(unhedged))], unhedged
    if max_nii_loss is not None:
        nii, nii_units = effects(lambda swaps: book.delta_nii(zero_rate, swaps).to_numpy())
        A = np.r_[A, np.c_[-nii_units, np.zeros(len(nii))]]
        b = np.r_[b, nii + max_nii_loss]
    n = units.shape[1]
    cost = np.r_[np.full(n, penalty), -1.0]
    bounds = [(0.0, max_notional)] * n + [(None, None)]
    solution = optimize.linprog(cost, A_ub=A, b_ub=b, bounds=bounds, method="highs")
    if not solution.success:
        raise RuntimeError(f"hedge optimisation failed: {solution.message}")
    paid, received = np.split(solution.x[:-1], [len(tenors)])
    notionals = paid - (received if allow_receive else 0.0)
    notionals = np.where(np.abs(notionals) < 1e-6, 0.0, notionals)
    swaps = [(float(notional), years) for notional, years in zip(notionals, tenors)]
    return evaluate_hedge(book, zero_rate, swaps, history, months)


def evaluate_hedge(
    book: BankBook, zero_rate, swaps, history: pd.DataFrame | None = None, months: int = 12
) -> Hedge:
    """Changes in EVE and NII of the book with some swaps."""
    eve, nii = book.delta_eve(zero_rate, swaps), book.delta_nii(zero_rate, swaps)
    past = (
        None if history is None else book.historical_eve_changes(zero_rate, history, months, swaps)
    )
    return Hedge(swaps, eve, nii, past)
