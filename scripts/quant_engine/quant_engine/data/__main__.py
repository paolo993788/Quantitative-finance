"""Download the official data used by the notebooks.

python -m quant_engine.data --start 2004-09-01 --end 2025-12-31
"""

from __future__ import annotations

import argparse

from . import ecb, fred
from .cache import cache_dir


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Download the official data of the notebooks.")
    parser.add_argument("--start", default="2004-09-01", help="first day of the yield curve")
    parser.add_argument("--end", default="2025-12-31", help="last day of the yield curve")
    args = parser.parse_args(argv)
    tables = {
        "exchange rates": ecb.fx_rates(refresh=True),
        "Svensson parameters": ecb.svensson_parameters(args.start, args.end, refresh=True),
        "Treasury bill rate": fred.treasury_bill_rate(refresh=True),
    }
    for name, table in tables.items():
        first, last = table.index[0], table.index[-1]
        print(f"{name}: {len(table):,} days from {first:%Y-%m-%d} to {last:%Y-%m-%d}")
    print(f"cached in {cache_dir('ecb').parent}")


if __name__ == "__main__":
    main()
