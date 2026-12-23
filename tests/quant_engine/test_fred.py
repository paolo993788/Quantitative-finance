"""Rate of the US Treasury bill, from a text in the format of FRED."""

from quant_engine.data import cache, fred


def test_missing_days_are_left_out(tmp_path, monkeypatch):
    monkeypatch.setenv("QUANT_ENGINE_DATA_DIR", str(tmp_path))
    text = "observation_date,DTB3\n2025-12-23,3.60\n2025-12-24,3.58\n2025-12-25,\n2025-12-26,.\n"
    (cache.cache_dir("fred") / "DTB3.csv").write_text(text, encoding="utf-8")
    rate = fred.treasury_bill_rate()
    assert rate.tolist() == [3.60, 3.58] and rate.name == "DTB3"
    assert fred.treasury_bill_rate(end="2025-12-23").tolist() == [3.60]
