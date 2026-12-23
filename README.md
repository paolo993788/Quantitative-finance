# Quantitative Finance

[![CI](https://github.com/paolo993788/Quantitative-finance/actions/workflows/ci.yml/badge.svg)](https://github.com/paolo993788/Quantitative-finance/actions/workflows/ci.yml)

<div align="justify">

**Derivatives pricing, hedging, market-risk and interest-rate-risk analytics with a C++17 engine driven from Python notebooks, validated against published benchmarks and applied to official European Central Bank data.**

The repository answers questions that a derivatives desk, a market-risk function, a bank's asset-liability committee or a corporate treasury actually face: how to price and hedge an option sold to a client, how much a hedged position can lose, whether a VaR model passes regulatory backtesting, how much capital a trading book requires under FRTB, whether the yield curve can be forecast, and which swap hedge keeps a bank's banking book within the supervisory limits. Numerically intensive parts (Monte Carlo, finite differences, Fourier integration, hundreds of maximum-likelihood fits, Kalman filtering) run in C++; analysis, validation and reporting stay in Python.

## Highlights

| Study | Main result |
| :--- | :--- |
| [FX option desk](notebooks/case_studies/fx_option_desk_hedging.ipynb) | On a six-month EUR/USD option sold to an Italian exporter and hedged daily, a constant-volatility model understates the 97.5% expected shortfall by a factor of about 4, compared with GARCH dynamics and historical shocks. The quote follows from the cost of capital on the simulated tail. |
| [FX market risk and FRTB capital](notebooks/risk_measurement/fx_garch_var_backtesting.ipynb) | Filtered historical simulation passes every backtest of the one-day 99% VaR on ECB rates (1.12% exceptions). Plain historical simulation fails and ends 2008 in the red zone. The FRTB charge is about 9% of the book, against 22% under Basel 2.5. |
| [Yield-curve dynamics and IRRBB](notebooks/risk_measurement/yield_curve_dynamics_and_irrbb.ipynb) | No dynamic Nelson-Siegel model beats the random walk over 2015-2025. The unhedged stylised bank loses 46% of Tier 1 when rates rise in parallel (limit 15%). Swaps fitted to the six supervisory scenarios alone still lose 18.5% in the worst historical year; two swaps fitted to scenarios and history keep every loss within 5.8%. |
| [Heston pricing and calibration](notebooks/derivatives_pricing/heston_pricing_and_calibration.ipynb) | Heston prices match the Fang-Oosterlee (2008) benchmark to 2e-8 and arbitrary-precision integration to 1e-12, and Crank-Nicolson converges at second order. A calibration to 78 quotes takes about 15 ms and an American put on a 1,600 x 1,600 grid 12 ms. |
| [Engines and tests](scripts/quant_engine/README.md) | Exact gradients for the GARCH, Heston and yield-curve estimations. Results are identical for any number of threads. Python tests compare the engines with independent implementations; 1,396 C++ checks run with warnings as errors and under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer. CI also executes every Python notebook offline. |

## Charts

The FX pricing and hedging results are simulations calibrated to market inputs. The VaR and yield-curve exercises use historical observations. The banking-book scenarios use a stylised balance sheet.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hedging_pnl-dark.png">
  <img alt="Distributions of the P&L of a six-month EUR call sold to an exporter and delta-hedged daily, under three models: the 97.5% expected shortfall is EUR 38.5 thousand with constant volatility, EUR 97 thousand with Heston and EUR 156 thousand with GARCH and historical shocks, four times the constant-volatility figure." src="docs/figures/hedging_pnl-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/hedging_frontier-dark.png">
  <img alt="Cost and risk of the delta hedge by rebalancing frequency: daily hedging costs EUR 2.2 thousand with a P&L standard deviation of EUR 41.6 thousand; weekly EUR 1.3 thousand and 48.6 thousand; monthly EUR 0.8 thousand and 69.7 thousand." src="docs/figures/hedging_frontier-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/var_exceptions-dark.png">
  <img alt="Yearly exceptions of the one-day 99% VaR for a book of four currencies against the euro, 2002-2025: historical simulation reaches 18 exceptions in 2008 (red zone) and is in the yellow or red zone in eight years; filtered historical simulation never exceeds 6 and is in the yellow zone in three years." src="docs/figures/var_exceptions-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/irrbb_hedging-dark.png">
  <img alt="Change in economic value of equity of a stylised euro area bank, % of Tier 1, under the six BCBS scenarios and in the worst historical 12-month curve move: unhedged losses reach 46% in parallel up and 49% in the worst year; a pay-fixed hedge fitted to the six scenarios leaves 17% in the worst year and a pay-or-receive hedge fitted to the six scenarios leaves 18%, both beyond the 15% threshold; a hedge fitted to scenarios and history keeps every loss within 6%." src="docs/figures/irrbb_hedging-light.png">
</picture>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/figures/yield_forecasts-dark.png">
  <img alt="Twelve-month forecast RMSE of three dynamic Nelson-Siegel models relative to the random walk, by maturity: in 2015-2021 the ratios range from 1.1 to 6, highest at short maturities; in 2022-2025 the VAR(1) and state-space models are between 0.78 and 1.0, while the direct AR(1) model stays above 1." src="docs/figures/yield_forecasts-light.png">
</picture>

The charts are drawn by `python -m quant_engine.charts.readme` with the same data, models and seeds as the notebooks (light and dark variants in `docs/figures/`).

[Figure generation and provenance](docs/figure-style.md#reproducing-the-figures)

## Catalogue

| Item | Business question | Data |
| :--- | :--- | :--- |
| [`scripts/quant_engine`](scripts/quant_engine/README.md) (library) | Reusable C++/Python engines for pricing, hedging simulation, GARCH risk models, backtests and regulatory capital | ECB, FRED loaders |
| [FX option desk: pricing and hedging](notebooks/case_studies/fx_option_desk_hedging.ipynb) | Which volatility should the desk quote for a EUR call / USD put sold to an exporter, how should it hedge, and how large is the model risk? | ECB EUR/USD, ECB AAA curve, US Treasury bill (FRED) |
| [FX market risk and FRTB capital](notebooks/risk_measurement/fx_garch_var_backtesting.ipynb) | Does a GARCH-based VaR/ES model pass regulatory backtests, and how much capital does the book need under FRTB and Basel 2.5? | ECB reference rates for USD, GBP, JPY, CHF |
| [Yield-curve dynamics and IRRBB](notebooks/risk_measurement/yield_curve_dynamics_and_irrbb.ipynb) | Can the ALCO steer the balance sheet on yield-curve forecasts, does the bank breach the EBA outlier tests, and which swap hedge brings it within limits? | ECB AAA yield curve, 2004-2025 |
| [Heston pricing and calibration](notebooks/derivatives_pricing/heston_pricing_and_calibration.ipynb) | Are the pricing engines accurate and fast enough for production-style calibration, and what drives the smile? | ECB AAA yield curve |
| [GARCH and VaR backtesting in R](notebooks/r_crosschecks/fx_garch_var_r.ipynb) (R) | Do an independent R estimation (fGarch) and independent backtest statistics reproduce the C++ risk engine? | ECB reference rates |

Each notebook states its assumptions, fixes its random seeds, validates the numbers it relies on and ends with conclusions and limitations. Figures and tables are written to `outputs/`.

## Architecture

Research notebooks call the Python package. Computationally intensive methods are implemented in C++17 and exposed through pybind11.

```mermaid
flowchart TD
    N[Research notebooks] --> P[Python package]
    P --> C[C++17 numerical core]
    P --> R[Research outputs]
    T[Tests] -.-> P
    T -.-> C
```

| Component | Source | Responsibility |
| :--- | :--- | :--- |
| Data | [`data/`](scripts/quant_engine/quant_engine/data) | One loader for each source (ECB, FRED) and synthetic stand-ins with the same functions. |
| Derivatives | [`pricing/`](scripts/quant_engine/quant_engine/pricing) | Black-Scholes, Heston, SABR and forward options; the hedge of an option and the desk of the case study. |
| Market risk | [`risk/`](scripts/quant_engine/quant_engine/risk) | GARCH volatility, value at risk and expected shortfall, backtests and regulatory capital. |
| Interest rates | [`rates/`](scripts/quant_engine/quant_engine/rates) | Euro yield curves, Nelson-Siegel models and forecasts, interest-rate risk of a banking book. |
| Numerical core | [C++ source](scripts/quant_engine/cpp/) | Numerical kernels and native bindings. |
| Figures | [`charts/`](scripts/quant_engine/quant_engine/charts) | Style, shared elements, one module with the figures of each notebook, and the figures of this page. |
| Validation suite | [Python tests](tests/quant_engine/), [C++ tests](scripts/quant_engine/cpp/tests/), [benchmarks](scripts/quant_engine/cpp/bench/) | Numerical and implementation checks, timings. |

Implementation and installation details: [package documentation](scripts/quant_engine/README.md).

## Getting started

Requirements: Python 3.10 or later and a C++17 compiler (Visual Studio Build Tools on Windows, Xcode Command Line Tools on macOS, GCC or Clang on Linux). From the repository root:

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r scripts/quant_engine/requirements.txt
python -m pip install -e scripts/quant_engine
python -m pytest tests/quant_engine
```

For the exact versions used by CI, install `scripts/quant_engine/requirements-lock.txt` instead of `requirements.txt`. The standalone C++ tests and sanitizer builds are described in the [library README](scripts/quant_engine/README.md#c-unit-tests-and-sanitizers), with the [timings of the engines](scripts/quant_engine/README.md#performance).

Open a notebook in Visual Studio Code (extensions *Python*, *Jupyter* and *C/C++*) and select the `.venv` environment as kernel. Official data are downloaded and cached on first use; set `QUANT_ENGINE_DATA_MODE=synthetic` to work offline. Details, methods and the full validation table are in the [project README](scripts/quant_engine/README.md).

The notebooks are stored with the outputs of a full run on official data (December 2026), so tables and charts can be read directly on GitHub. The R notebooks in [`notebooks/r_crosschecks/`](notebooks/r_crosschecks/README.md) recompute the main results with independent R packages; they need R 4.2 or later: run `Rscript notebooks/r_crosschecks/install_packages.R` once and select the **R** kernel.

## Repository layout

```text
.
├── notebooks/                   derivatives_pricing/, risk_measurement/, case_studies/, checks in R
├── scripts/quant_engine/        package, C++ engine (cpp/), dependency files and documentation
│   └── quant_engine/
│       ├── data/                one loader for each source, synthetic data
│       ├── pricing/             option models, delta hedging, the desk of the case study
│       ├── risk/                GARCH volatility, risk measures, backtests, capital
│       ├── rates/               yield curves, Nelson-Siegel models, banking book
│       ├── charts/              style, one module with the figures of each notebook, README figures
│       └── notebook.py          start of a notebook, timings
├── tests/quant_engine/          one test file for each module, in the same folders
├── docs/                        figure guide, project README template, publishing workflow
├── data/                        download cache (ignored by Git) and small examples
└── outputs/                     generated figures and tables (ignored by Git)
```

## Roadmap

Arbitrage-free Nelson-Siegel and shadow-rate term-structure models; behavioural deposit models estimated on ECB MFI interest-rate statistics; SABR surfaces across expiries and local volatility for FX and equity smiles; jump-diffusion and Lévy models; LSTM volatility forecasts benchmarked against GARCH; deep hedging with transaction costs; CVA for the FX option case study.

## Conventions

- Each project documents its purpose, inputs, outputs and exact run command, following the [project README template](docs/script-template.md).
- Notebooks tell, modules compute: a cell takes one step, the calculations are in the module of the topic and the figures in the module of `charts/` with the name of the notebook.
- Model assumptions, parameter values, calibration data, conventions and sources are stated explicitly.
- Numerical methods are validated against closed-form solutions or published benchmarks, with justified tolerances.
- Simulations use a fixed, documented random seed and report Monte Carlo standard errors.
- Market data is committed only when its license allows redistribution; otherwise, the repository provides the code to download it.
- Paths are relative to the repository root, and no credentials or confidential data are ever committed.

## Development workflow

Changes follow the [publishing workflow](docs/publishing.md). Every pull request runs the [CI workflow](.github/workflows/ci.yml): layout and lint of the code (`ruff.toml`), the Python tests on Python 3.10-3.12, the C++ tests with GCC and Clang and under sanitizers, and every Python notebook offline on synthetic data. The [`CLAUDE.md`](CLAUDE.md) file provides project instructions for [Claude Code](https://claude.com/claude-code), so that AI-assisted contributions meet the same standards.

## Disclaimer

Research and educational code. Results depend on the stated assumptions and are not investment advice or a validated production model.

## License

Released under the [MIT License](LICENSE).

</div>
