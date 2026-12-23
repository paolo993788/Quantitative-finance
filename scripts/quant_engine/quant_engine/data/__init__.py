"""Market data, by source.

- `ecb`: exchange rates of the euro and parameters of the euro area yield curve;
- `fred`: rate of the 3-month US Treasury bill;
- `synthetic`: random stand-ins with the same functions, for the tests and the offline mode;
- `cache`: folders of the downloaded files.

The European Central Bank permits the reuse of its data with acknowledgement of the source, see
https://www.ecb.europa.eu/services/using-our-site/disclaimer/html/index.en.html. The US rate is in
the public domain (Board of Governors of the Federal Reserve System, H.15).
"""

from . import synthetic
from .cache import cache_dir, repository_root
from .ecb import SVENSSON_COLUMNS, fx_rates, svensson_parameters
from .fred import treasury_bill_rate

__all__ = [
    "SVENSSON_COLUMNS",
    "cache_dir",
    "fx_rates",
    "repository_root",
    "svensson_parameters",
    "synthetic",
    "treasury_bill_rate",
]
