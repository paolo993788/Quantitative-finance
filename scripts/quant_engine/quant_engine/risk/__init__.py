"""Volatility and market risk of a portfolio.

- `garch`: estimation, simulation and rolling forecasts of GARCH and GJR-GARCH models;
- `measures`: value at risk and expected shortfall, and statistics of the returns;
- `backtesting`: tests of the forecasts against the realised losses;
- `capital`: regulatory capital under FRTB and Basel 2.5.

Returns are profits. Value at risk (VaR) and expected shortfall (ES) are positive losses, for a tail
probability `alpha`: 0.01 for a VaR at 99%.
"""
