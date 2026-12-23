"""European Central Bank: exchange rates and yield curve of the euro area.

- Euro foreign exchange reference rates, in units of foreign currency for one euro, since 4 January
  1999: https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip
- Yield curve of the AAA-rated central government bonds of the euro area: daily parameters of the
  Svensson model, since 6 September 2004 (ECB Data Portal, dataset YC, series
  YC.B.U2.EUR.4F.G_N_A.SV_C_YM.{BETA0,BETA1,BETA2,BETA3,TAU1,TAU2}).
"""

from __future__ import annotations

import io
import zipfile

import pandas as pd

from .cache import cache_dir, download

FX_URL = "https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip"
YIELD_CURVE_URL = (
    "https://data-api.ecb.europa.eu/service/data/YC/"
    "B.U2.EUR.4F.G_N_A.SV_C_YM.BETA0+BETA1+BETA2+BETA3+TAU1+TAU2"
    "?format=csvdata&startPeriod={start}&endPeriod={end}"
)
CURRENCIES = ("USD", "GBP", "JPY", "CHF")
SVENSSON_COLUMNS = ["BETA0", "BETA1", "BETA2", "BETA3", "TAU1", "TAU2"]

# --------------------------------------------------------------------------- exchange rates


def parse_fx_csv(text: str) -> pd.DataFrame:
    """Rates by day and currency from eurofxref-hist.csv, where "N/A" marks a missing value."""
    options = {"na_values": ["N/A"], "index_col": "Date", "parse_dates": ["Date"]}
    frame = pd.read_csv(io.StringIO(text), **options)
    frame = frame.loc[:, [c for c in frame.columns if c and not c.startswith("Unnamed")]]
    return frame.sort_index().astype(float)


def fx_rates(currencies=CURRENCIES, start=None, end=None, refresh=False) -> pd.DataFrame:
    """Reference rates of the chosen currencies, in units for one euro."""
    path = cache_dir("ecb") / "eurofxref-hist.zip"
    if refresh or not path.exists():
        download(FX_URL, path)
    with zipfile.ZipFile(path) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        frame = parse_fx_csv(archive.read(name).decode("utf-8"))
    missing = [c for c in currencies if c not in frame.columns]
    if missing:
        raise KeyError(f"currencies not available in the ECB file: {missing}")
    frame = frame.loc[start:end, list(currencies)].dropna(how="all")
    frame.attrs["source"] = (
        f"European Central Bank, euro foreign exchange reference rates ({FX_URL})"
    )
    return frame


# --------------------------------------------------------------------------- yield curve


def parse_yield_curve_csv(text: str) -> pd.DataFrame:
    """Svensson parameters by day from the `csvdata` format of the ECB Data Portal."""
    raw = pd.read_csv(io.StringIO(text))
    parameter = raw["KEY"].str.split(".").str[-1] if "KEY" in raw else raw["DATA_TYPE_FM"]
    long = raw.assign(parameter=parameter, date=pd.to_datetime(raw["TIME_PERIOD"]))
    table = long.pivot_table(index="date", columns="parameter", values="OBS_VALUE", aggfunc="last")
    missing = [c for c in SVENSSON_COLUMNS if c not in table.columns]
    if missing:
        raise ValueError(f"unexpected ECB response, missing parameters: {missing}")
    return table[SVENSSON_COLUMNS].sort_index().astype(float)


def svensson_parameters(start: str, end: str, refresh=False) -> pd.DataFrame:
    """Daily parameters of the AAA yield curve, one column for each of `SVENSSON_COLUMNS`."""
    path = cache_dir("ecb") / f"yc_svensson_{start}_{end}.csv"
    if refresh or not path.exists():
        download(YIELD_CURVE_URL.format(start=start, end=end), path)
    table = parse_yield_curve_csv(path.read_text(encoding="utf-8"))
    table.attrs["source"] = (
        "European Central Bank, euro area yield curves (AAA), Svensson parameters"
    )
    return table
