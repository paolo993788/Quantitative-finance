"""Exchange rates and yield curve of the ECB, from texts in the official formats."""

import zipfile

import numpy as np
import pytest

from quant_engine.data import SVENSSON_COLUMNS, cache, ecb

FX_SAMPLE = """Date,USD,JPY,BGN,GBP,CHF,
2024-01-03,1.0919,155.13,1.9558,0.86265,0.9291,
2024-01-02,1.0956,155.34,N/A,0.86760,0.9272,
"""

PARAMETERS = dict(zip(SVENSSON_COLUMNS, [2.1, 1.6, -2.5, 3.0, 1.2, 9.5]))
YC_HEADER = (
    "KEY,FREQ,REF_AREA,CURRENCY,PROVIDER_FM,INSTRUMENT_FM,PROVIDER_FM_ID,DATA_TYPE_FM,"
    "TIME_PERIOD,OBS_VALUE"
)
YC_ROWS = [
    f"YC.B.U2.EUR.4F.G_N_A.SV_C_YM.{name},B,U2,EUR,4F,G_N_A,SV_C_YM,{name},2024-01-02,{value}"
    for name, value in PARAMETERS.items()
]


def test_parse_fx_file():
    frame = ecb.parse_fx_csv(FX_SAMPLE)
    assert list(frame.columns) == ["USD", "JPY", "BGN", "GBP", "CHF"]
    assert frame.index.is_monotonic_increasing
    assert frame.loc["2024-01-03", "USD"] == pytest.approx(1.0919)
    assert np.isnan(frame.loc["2024-01-02", "BGN"])


def test_parse_yield_curve_file():
    table = ecb.parse_yield_curve_csv("\n".join([YC_HEADER, *reversed(YC_ROWS)]))
    assert list(table) == SVENSSON_COLUMNS
    assert table.loc["2024-01-02"].to_dict() == PARAMETERS
    with pytest.raises(ValueError, match="missing parameters.*TAU2"):
        ecb.parse_yield_curve_csv("\n".join([YC_HEADER, *YC_ROWS[:-1]]))


def test_rates_from_the_cached_archive(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_ENGINE_DATA_DIR", str(tmp_path))
    with zipfile.ZipFile(cache.cache_dir("ecb") / "eurofxref-hist.zip", "w") as archive:
        archive.writestr("eurofxref-hist.csv", FX_SAMPLE)
    rates = ecb.fx_rates(("CHF", "USD"), start="2024-01-03")
    assert list(rates) == ["CHF", "USD"] and rates.iloc[0].tolist() == [0.9291, 1.0919]
    assert "European Central Bank" in rates.attrs["source"]
    assert len(ecb.fx_rates(("USD", "BGN"))) == 2  # a day without one of the two rates stays
    with pytest.raises(KeyError, match="not available in the ECB file.*XYZ"):
        ecb.fx_rates(("USD", "XYZ"))
