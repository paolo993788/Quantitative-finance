"""Option pricing, volatility and interest-rate risk, with engines in C++.

In reading order:

- `data`: official loaders by source, and synthetic stand-ins with the same functions;
- `pricing`: Black-Scholes, Heston, SABR and forward options, and the hedge of an option sale;
- `risk`: GARCH volatility, value at risk and expected shortfall, backtests and capital;
- `rates`: euro yield curves, Nelson-Siegel models and the interest-rate risk of a banking book;
- `charts`: style, shared elements and one module with the figures of each notebook;
- `notebook`: what every notebook does at the start, after a chart and after a table.

The compiled extension `quant_engine._core` has the numerical engines: Black-Scholes, finite
differences, Heston by Fourier integrals and Monte Carlo, the simulation of the hedge, GARCH models
and the Kalman filter of the Nelson-Siegel model. The Python modules add reference implementations,
used to validate them, and the analysis.
"""

__version__ = "0.1.0"

try:
    from . import _core  # noqa: F401
except ImportError as exc:  # pragma: no cover - depends on the local build
    _core = None
    _IMPORT_ERROR = exc
else:
    _IMPORT_ERROR = None

HAS_CPP = _core is not None


def require_cpp():
    """Return the compiled extension or raise an informative error."""
    if _core is None:
        raise ImportError(
            "The C++ extension quant_engine._core is not built. From the repository root run "
            "`python -m pip install -e scripts/quant_engine` (a C++17 compiler is required)."
        ) from _IMPORT_ERROR
    return _core
