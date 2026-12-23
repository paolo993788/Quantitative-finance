"""Federal Reserve Bank of St. Louis (FRED): rate of the 3-month US Treasury bill.

Series DTB3, secondary market rate, percent a year, published by the Board of Governors of the
Federal Reserve System (H.15).
"""

from __future__ import annotations

import io

import pandas as pd

from .cache import cache_dir, download

FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv?id={series}"


def parse_csv(text: str) -> pd.Series:
    """A series from fredgraph.csv: dates, then values, where "." or a blank is a missing one."""
    frame = pd.read_csv(io.StringIO(text), na_values=[".", ""])
    dates, name = frame.columns[:2]
    values = pd.to_numeric(frame[name], errors="coerce").to_numpy()
    index = pd.DatetimeIndex(pd.to_datetime(frame[dates]), name="date")
    return pd.Series(values, index=index, name=name).dropna().sort_index()


def treasury_bill_rate(start=None, end=None, refresh=False) -> pd.Series:
    """Daily rate of the 3-month US Treasury bill, percent a year."""
    path = cache_dir("fred") / "DTB3.csv"
    if refresh or not path.exists():
        download(FRED_URL.format(series="DTB3"), path)
    series = parse_csv(path.read_text(encoding="utf-8")).loc[start:end]
    series.attrs["source"] = "FRED, Federal Reserve Bank of St. Louis, series DTB3"
    return series
