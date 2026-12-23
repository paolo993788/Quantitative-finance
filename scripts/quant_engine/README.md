# Quant engine: C++ pricing and risk engines for Python

<div align="justify">

A C++17 library exposed to Python with pybind11, used by the notebooks of this repository. It prices European and American options (Black-Scholes closed form, Crank-Nicolson finite differences with policy iteration, Heston Fourier integration and Quadratic-Exponential Monte Carlo), simulates the profit and loss of discretely delta-hedged option positions under GBM, Heston and GARCH filtered-historical-simulation dynamics, estimates GARCH-family models for rolling Value at Risk and Expected Shortfall, and runs the Kalman filter of the dynamic Nelson-Siegel yield-curve model. The estimators use exact gradients of their objective functions, computed in C++. The Python package adds NumPy/SciPy reference implementations for validation, Heston calibration, VaR/ES backtests, FRTB and Basel 2.5 capital calculations, yield-curve factor models and forecast evaluation, interest-rate risk in the banking book (IRRBB) with swap-hedge optimisation, and loaders for official data from the European Central Bank and FRED.

## Map

| Module | Content | Notebook |
| :--- | :--- | :--- |
| [`data`](quant_engine/data) | `ecb` and `fred`: official loaders; `synthetic`: random data with the same functions; `cache`: downloaded files | all |
| [`pricing`](quant_engine/pricing) | `black_scholes`: reference prices, Greeks and binomial tree; `finite_difference`: American options on a grid; `heston`: Fourier and Monte Carlo prices, calibration | [Heston](../../notebooks/derivatives_pricing/heston_pricing_and_calibration.ipynb) |
| | `hedging`: simulation of the hedge of a short option; `option_desk`: the option of the case study | [option desk](../../notebooks/case_studies/fx_option_desk_hedging.ipynb) |
| | `forward_options` and `sabr`: Bachelier, shifted Black and the SABR smile | [example below](#european-interest-rate-options) |
| [`risk`](quant_engine/risk) | `garch`: volatility models and rolling forecasts | [VaR](../../notebooks/risk_measurement/fx_garch_var_backtesting.ipynb), [option desk](../../notebooks/case_studies/fx_option_desk_hedging.ipynb) |
| | `measures`: VaR and expected shortfall; `backtesting`: tests of the forecasts; `capital`: FRTB and Basel 2.5 | [VaR](../../notebooks/risk_measurement/fx_garch_var_backtesting.ipynb) |
| [`rates`](quant_engine/rates) | `curves`: zero rates and principal components; `nelson_siegel`: dynamic model; `forecasting`: out-of-sample accuracy | [yield curve](../../notebooks/risk_measurement/yield_curve_dynamics_and_irrbb.ipynb) |
| | `cashflows`, `irrbb` and `banking_book`: positions, supervisory scenarios, the bank and its hedges | [yield curve](../../notebooks/risk_measurement/yield_curve_dynamics_and_irrbb.ipynb) |
| [`charts`](quant_engine/charts) | `style`, `elements`, one module with the figures of each notebook, `readme` | all |
| [`notebook`](quant_engine/notebook.py) | Style, output folder and source of the data, set at the start of a notebook; timing of a call | all |

## Requirements

- Python 3.10 or later (developed and tested with Python 3.11).
- A C++17 compiler:
  - Windows: Visual Studio 2019 or later, or the free *Build Tools for Visual Studio* with the "Desktop development with C++" workload;
  - macOS: Xcode Command Line Tools (`xcode-select --install`);
  - Linux: GCC 9 or later, or Clang 10 or later.
- Python dependencies: [`requirements.txt`](requirements.txt) (NumPy, SciPy, pandas, Matplotlib, pybind11, pytest, ipykernel). No other C++ libraries are needed.
- Development tools: [`requirements-dev.txt`](requirements-dev.txt) (ruff, nbconvert).
- Exact versions: [`requirements-lock.txt`](requirements-lock.txt) pins the two files above to versions that pass the test suite and execute every notebook (Python 3.11, Linux). CI installs it on Python 3.11 and the unpinned files on 3.10 and 3.12.
- For the standalone C++ tests and benchmarks: CMake 3.16 or later (Ninja optional).

## Usage

### Set-up (from the repository root)

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r scripts/quant_engine/requirements.txt
python -m pip install -e scripts/quant_engine
```

For the exact environment used by CI, install `requirements-lock.txt` instead of `requirements.txt`. The last command compiles `cpp/bindings.cpp` into the extension module `quant_engine._core` and installs the package in editable mode. After editing any C++ file, run it again to rebuild.

### Visual Studio Code

1. Install the *Python*, *Jupyter* and *C/C++* extensions.
2. Open the repository folder, then select the `.venv` interpreter (*Python: Select Interpreter*).
3. Open a notebook in `notebooks/` and choose the same environment as kernel (*Select Kernel*).
4. For C++ IntelliSense, add the pybind11 and Python include folders to the C/C++ configuration; the command `python -m pybind11 --includes` prints them.

### Tests and data

```bash
python -m pytest tests/quant_engine                           # validation suite
ruff check . && ruff format --check .                         # lint and layout (ruff.toml)
python -m quant_engine.data                                   # optional: pre-download the official data
python -m quant_engine.charts.readme                          # charts of the README

# Standalone C++ tests (strict warnings; add -DQE_SANITIZE=address,undefined or =thread) and benchmarks
cmake -S scripts/quant_engine/cpp -B build/cpp -G Ninja -DCMAKE_BUILD_TYPE=RelWithDebInfo
cmake --build build/cpp && ctest --test-dir build/cpp --output-on-failure
cmake -S scripts/quant_engine/cpp -B build/cpp-release -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/cpp-release && build/cpp-release/core_bench
```

### Notebooks

| Notebook | Content |
| :--- | :--- |
| [`notebooks/derivatives_pricing/heston_pricing_and_calibration.ipynb`](../../notebooks/derivatives_pricing/heston_pricing_and_calibration.ipynb) | ECB discount curve, validation of the finite-difference, Fourier and Monte Carlo engines, Heston smiles, calibration and American puts. |
| [`notebooks/risk_measurement/fx_garch_var_backtesting.ipynb`](../../notebooks/risk_measurement/fx_garch_var_backtesting.ipynb) | GJR-GARCH-t and filtered historical simulation VaR/ES for a currency portfolio on ECB reference rates, regulatory backtests and FRTB versus Basel 2.5 capital. |
| [`notebooks/case_studies/fx_option_desk_hedging.ipynb`](../../notebooks/case_studies/fx_option_desk_hedging.ipynb) | Case study: pricing, delta hedging, model risk, hedging frequency and a risk-based quote for a EUR/USD option sold to an exporter. |
| [`notebooks/risk_measurement/yield_curve_dynamics_and_irrbb.ipynb`](../../notebooks/risk_measurement/yield_curve_dynamics_and_irrbb.ipynb) | Case study for a bank's ALCO: PCA and dynamic Nelson-Siegel models of the ECB curve (two-step and Kalman maximum likelihood), out-of-sample forecasts with Diebold-Mariano tests, EVE and NII under the BCBS scenarios, EBA outlier tests and minimax swap hedges. |

The notebooks download official data by default. Set the environment variable `QUANT_ENGINE_DATA_MODE=synthetic` before starting Jupyter to run them offline on synthetic data.

### European interest-rate options

Use Bachelier for a normal volatility quote and shifted Black–76 for a shifted lognormal quote. Both pricers accept NumPy-broadcastable inputs and use a closed form. A call represents a payer swaption and a put a receiver swaption. Supply the discounted swap annuity times notional as `pv_factor` for a physically settled swaption, or the discount factor for a unit payoff paid at expiry. Obtain the forward and annuity from curves consistent with the contract's conventions.

Rates and shifts are decimals. Under Bachelier, `0.0060` denotes 60 basis points of normal volatility per square root year. Under shifted Black, `0.25` denotes 25% annualised volatility. Expiry is a year fraction. The two volatility quote conventions require different values for the same premium.

```python
import numpy as np

from quant_engine.pricing.forward_options import bachelier_price, shifted_black76_price
from quant_engine.pricing.sabr import SabrParameters, fit_sabr, sabr_implied_volatility

forward, expiry, shift = -0.004, 3.0, 0.025
strikes = forward + np.linspace(-0.012, 0.018, 13)
annuity = 4.7  # discounted annuity per unit notional

# Synthetic quotes for a single expiry.
quotes = sabr_implied_volatility(
    forward, strikes, expiry, SabrParameters(0.034, 0.5, -0.32, 0.65), shift=shift
)
fit = fit_sabr(forward, strikes, expiry, quotes, beta=0.5, shift=shift)
volatility = sabr_implied_volatility(forward, strikes, expiry, fit.parameters, shift=shift)
payer_pv = shifted_black76_price(
    forward, strikes, expiry, volatility, shift=shift, pv_factor=annuity
)

# Separate single-strike example using a normal volatility quote.
normal_payer_pv = bachelier_price(forward, 0.0, expiry, 0.0060, pv_factor=annuity)
```

The shifted SABR fit holds beta and the shift fixed and estimates alpha, rho and nu by minimising errors in quoted volatility. At least four distinct strikes are required. The result includes the volatility RMSE and the number of optimiser evaluations. The Hagan expansion uses the analytic at-the-money limit and applies to the part of the smile where the asymptotic approximation is accurate. Check strike monotonicity and convexity on quoted and interpolated prices before using a fit. The module does not enforce static arbitrage across strikes or expiries, construct curves or handle cash-settled pricing conventions. The example uses synthetic inputs.

The package follows the separation between market inputs and model evaluation illustrated by the public GS Quant pricing context. QuantLib regression values, numerical integration and payer–receiver parity provide independent checks of the published pricing methods. [GS Quant pricing context](https://github.com/goldmansachs/gs-quant/blob/master/gs_quant/markets/core.py) · [Hagan et al.](https://lesniewski.us/papers/published/ManagingSmileRisk.pdf) · [Black](https://doi.org/10.1016/0304-405X(76)90024-6) · [Bachelier](https://www.numdam.org/item/ASENS_1900_3_17__21_0/) · [QuantLib SABR fixtures](https://github.com/lballabio/QuantLib/blob/master/test-suite/interpolations.cpp#L1337-L1380) · [OpenGamma Strata swaption calibration](https://github.com/OpenGamma/Strata/blob/main/modules/pricer/src/main/java/com/opengamma/strata/pricer/swaption/SabrSwaptionCalibrator.java)

Run `python scripts/quant_engine/bench_rates.py` from the repository root to time a 20,000-strike batch, a 13-quote calibration and a set of historical EVE shocks. The benchmark compares batch results with scalar calls on identical inputs. By default the curves are synthetic. Use `--official-eve` to use the ECB AAA curve history and set `QUANT_ENGINE_DATA_DIR` to the existing data cache for a reproducible run.

## Inputs

| Name | Format | Description |
| :--- | :--- | :--- |
| ECB euro foreign exchange reference rates | ZIP with CSV, downloaded from `https://www.ecb.europa.eu/stats/eurofxref/eurofxref-hist.zip` | Daily fixings since 4 January 1999, units of foreign currency per euro. |
| ECB euro area yield curve (AAA) | CSV from the ECB Data Portal, series `YC.B.U2.EUR.4F.G_N_A.SV_C_YM.{BETA0..BETA3,TAU1,TAU2}` | Daily Svensson parameters: betas in percent, taus in years. |
| US 3-month Treasury bill rate | CSV from FRED, series `DTB3` (Federal Reserve H.15) | Percent; converted to continuous compounding with $\ln(1 + y)$ as an approximation. |

Downloads are cached in `data/raw/ecb/` and `data/raw/fred/`, which Git ignores. The environment variable `QUANT_ENGINE_DATA_DIR` changes the base cache folder. The ECB allows reuse of its statistics free of charge provided the source is acknowledged and Federal Reserve data are in the public domain; the data are downloaded rather than committed, so that the source and version remain explicit. If an interest rate cannot be downloaded, the case-study notebook prints a warning and uses the documented assumption.

## Outputs

| File | Description |
| :--- | :--- |
| `outputs/heston_pricing/*.png` | Figures of the pricing notebook (curve, convergence, QE bias, smiles, calibration, American put). |
| `outputs/fx_var_backtesting/*.png`, `backtest_summary.csv` | Figures, backtest table and capital chart of the risk notebook. |
| `outputs/fx_option_desk/*.png`, `management_summary.txt` | P&L distributions, hedging frontier, pricing chart and the management summary of the case study. |
| `outputs/yield_curve_irrbb/*.png` | Zero curves, PCA loadings, Nelson-Siegel factors, forecast accuracy by regime, IRRBB scenarios, historical EVE changes and hedge comparison. |
| `docs/figures/*-light.png`, `*-dark.png` | README charts drawn by `python -m quant_engine.charts.readme` (official data; `--synthetic` offline); the only generated files committed. |

## Method

**Conventions.** Rates and dividend yields are continuously compounded; maturities are year fractions. The ECB Svensson curve gives continuously compounded zero rates of AAA-rated euro area central government bonds, used as a proxy for the risk-free rate. Returns in the risk module are daily log-returns in percent; VaR and ES are positive losses.

**Black-Scholes-Merton** (`cpp/black_scholes.hpp`): closed-form prices and Greeks; implied volatility by Newton iterations safeguarded with bisection, NaN outside the no-arbitrage bounds.

**Finite differences** (`cpp/finite_difference.hpp`):

- **Grid and time stepping:** Crank-Nicolson in log-price on a uniform grid centred on $S_0$ (half-width 5 standard deviations plus the log-moneyness), Dirichlet boundaries, Rannacher start (the first two steps replaced by four implicit Euler half steps).
- **American exercise:** each step is a linear complementarity problem, solved by policy iteration (Howard's algorithm; Bokanowski, Maroso and Zidani, 2009; Reisinger and Witte, 2012). The option is exercised on a set of nodes, the tridiagonal system is solved exactly on the others, and the set is updated until it stops changing. Starting from the set of the previous step, a one-year put needs 1.1 iterations a step on average.
- **Independent check:** projected SOR (relaxation 1.2, tolerance $10^{-12} K$) solves the same problem and remains available as `solver="psor"`. On the same put it needs 49 sweeps a step and about 95 times the computing time.
- **Critical price:** located between the grid nodes, at the vertex of the parabola through the early-exercise premium of the nodes next to the exercise region (value matching and smooth pasting).

**Heston** (`cpp/heston.hpp`): European calls are priced with a single Fourier integral (Lewis, 2001) and a Black-Scholes control variate (Andersen and Piterbarg, 2010),

$$C = C_{BS}(w) - \frac{\sqrt{SK}\thinspace e^{-(r+q)T/2}}{\pi}\int_0^\infty \mathrm{Re}\left[e^{iux}\left(\psi(u)-e^{-\frac{w}{2}\left(u^2+\frac14\right)}\right)\right]\frac{du}{u^2+\frac14},\qquad x=\ln(F/K),$$

where $\psi(u)=\mathrm{E}\left[(S_T/F)^{\frac12+iu}\right]$ is in the "little Heston trap" form of Albrecher et al. (2007) and $w$ is the expected integrated variance. Puts follow from put-call parity.

- **Integration:** 16-point Gauss-Legendre panels, as wide as the scale of the integrand, until a bound on the tail falls below $10^{-14}$. Options with the same maturity share the evaluations of $\psi$.
- **Calibration** (`pricing.heston`): `scipy.optimize.least_squares` minimises vega-weighted price errors with the exact Jacobian. The derivatives of $\psi$ with respect to the five parameters are in closed form, as in Cui, del Baño Rollin and Germano (2017), so prices and Jacobian together cost less than twice the prices alone.
- **Monte Carlo:** QE scheme of Andersen (2008) with $\psi_c = 1.5$ and central discretisation ($\gamma_1=\gamma_2=\tfrac12$), without martingale correction.

**GARCH** (`cpp/garch.hpp`, `cpp/optimize.hpp`):

- **Models:** GARCH(1,1) and GJR-GARCH(1,1) with Gaussian or unit-variance Student-t innovations; the recursion starts from the sample variance.
- **Estimation:** maximum likelihood by BFGS. One backward (adjoint) pass over the sample gives the exact gradient. The coordinates enforce $\omega,\alpha,\beta,\alpha+\gamma>0$, $\nu>2$ and $\alpha+\gamma/2+\beta<1$ by construction, without penalties.
- **Local optima:** windows of daily returns can have several, so the fit starts from three points (moderate persistence, near-integrated variance, large short-lived reactions) and keeps the best. In 3,168 fits on rolling windows of the four currencies, a restarted Nelder-Mead simplex stops more than $10^{-3}$ below the highest log-likelihood found in 7.4% of the cases, this procedure in 0.2%. The simplex is kept as a fallback and as a check (`method="nelder-mead"`).
- **Rolling forecasts:** the model is refitted every `refit_every` days on a moving window; fits run in parallel. Filtered historical simulation uses the empirical quantile (linear interpolation) of the standardised residuals of the window.

**Backtests and capital** (`risk.backtesting`, `risk.capital`): Kupiec proportion of failures, Christoffersen independence and conditional coverage, Basel traffic light, Acerbi-Szekely $Z_2$ for ES. FRTB internal-models charge from the 10-day 97.5% ES on overlapping returns calibrated to the worst 12-month window, $\max(\text{IMCC} _ {t-1}, m_c\thinspace\overline{\text{IMCC}} _ {60})$ with $m_c$ from 1.5 (green zone) to 2.0 (red zone); Basel 2.5 charge from 99% VaR and stressed VaR with square-root-of-time scaling and multiplier 3 plus the traffic-light add-on.

**Delta-hedging simulator** (`cpp/hedging.hpp`, `pricing.hedging`): the dealer sells a European option priced at one volatility and holds the Black-Scholes/Garman-Kohlhagen delta computed at another, rebalanced every $k$ steps; cash accrues at the domestic rate, the underlying position at the foreign rate (or dividend yield), each trade pays a proportional cost, and the payoff is settled at maturity. The underlying follows GBM, Heston (QE scheme) or GJR-GARCH with resampled standardised residuals (filtered historical simulation). Paths are shared across hedging policies (common random numbers) and blocks of 1,024 paths have their own random streams.

**Yield-curve factor models** (`rates.curves`, `rates.nelson_siegel`, `rates.forecasting`, `cpp/term_structure.hpp`): month-end zero rates from the ECB Svensson parameters at 11 maturities (3 months to 30 years).

- **Principal components** of the covariance of monthly changes, with sign conventions for level, slope and curvature.
- **Two-step dynamic Nelson-Siegel** (Diebold and Li, 2006): decay fixed at 0.0609 per month and AR(1) or VAR(1) factors.
- **One-step state-space model** (Diebold, Rudebusch and Aruoba, 2006): $y_t = \Lambda(\lambda) f_t + e_t$, $f_t - \mu = A(f_{t-1}-\mu) + u_t$, with the state started from its unconditional distribution, $Q$ parameterised by its Cholesky factor and measurement standard deviations either free by maturity or common.
- **Likelihood and score:** the C++ filter updates with the Woodbury identity and the matrix determinant lemma (only 3 x 3 factorisations per date, missing values skipped). The exact gradient follows from the smoothed factors by Fisher's identity (Koopman and Shephard, 1992) and costs about as much as the likelihood.
- **Maximisation:** BFGS restarted from its own solution until it stops improving, then Newton steps while the Hessian (differences of the exact gradient) is positive definite. Convergence is checked on the exact gradient, and standard errors come from the inverse Hessian.
- **Degenerate optima:** with free measurement variances some maturities become observed without error on the ECB curve. The measurement standard deviations therefore have a floor of 0.01 bp, the estimation also starts from the common-variance optimum, and the notebook relies on the common-variance model.

**Forecast evaluation**: recursive expanding-window forecasts at 1, 6 and 12 months (random walk; two-step DNS with direct AR(1) or iterated VAR(1); state-space DNS re-estimated every 12 months), each using data up to the origin only; Diebold-Mariano test on squared errors with $h-1$ autocovariances and the Harvey, Leybourne and Newbold (1997) correction.

**IRRBB** (`rates.irrbb`, `rates.cashflows`, `rates.banking_book`): the six standardised scenarios of BCBS (2016) with euro shock sizes (parallel 200 bp, short 250 bp, long 100 bp), the post-shock floor of EBA/GL/2022/14 (-150 bp rising by 3 bp a year to 0% at 50 years, or the observed rate when lower), EVE as the present value of all interest-rate cash flows at continuously compounded zero rates, NII over one year with a constant balance sheet by the repricing-gap method, and the EBA supervisory outlier tests (EVE decline above 15% of Tier 1, NII decline above 5%). The stylised bank's behavioural assumptions are stated in the module: mortgage prepayment at a constant rate scaled by the BCBS scenario multipliers (closed-form cash flows of the pool), non-maturity deposits split into an overnight part and a core part slotted evenly over a fixed horizon, quarterly repricing of floating items. Swaps are valued as a floating leg worth par at the next reset against a fixed bullet leg at the par rate. The hedge that maximises the worst EVE change over a scenario set (the six BCBS scenarios, optionally with every historical 12-month curve move) is a linear programme solved with HiGHS, with optional receive-fixed swaps, a gross-notional penalty and an NII constraint.

Historical EVE shocks reuse the same base cash flows and rate floor for all scenarios. The Svensson curve and discounting are evaluated in bounded NumPy batches. The tests compare the result with a row-by-row calculation with active floors and both payer and receiver swaps.

**Random numbers and parallelism** (`cpp/random.hpp`, `cpp/parallel.hpp`): xoshiro256** seeded through SplitMix64 and Box-Muller normals, instead of the implementation-defined `std::normal_distribution`, so a seed gives the same numbers with any compiler. Monte Carlo paths are simulated in blocks of 4,096 with one random stream per block and block sums are combined in a fixed order: results are identical for any number of threads. Every notebook fixes its seed (`SEED`) and reports standard errors.

## Verification

Run `python -m pytest tests/quant_engine` from the repository root. The main checks and their tolerances:

| Check | Tolerance and justification |
| :--- | :--- |
| C++ Black-Scholes prices and Greeks vs NumPy/SciPy | relative $10^{-12}$ for prices, $10^{-10}$ for Greeks: same formulas, rounding only |
| Greeks vs central finite differences | relative $10^{-6}$ ($10^{-4}$ for gamma): truncation error of the differences |
| Implied volatility round trip | $10^{-9}$ in volatility |
| Shifted SABR versus published QuantLib values | Absolute error at most $10^{-12}$ in Black volatility |
| SABR expansion near the money vs the exact ratio $z/x(z)$ with $\beta = 1$ and no time to expiry | relative $10^{-11}$ |
| Shifted SABR calibration on noise-free synthetic quotes | Volatility RMSE below $10^{-10}$ |
| Heston vs Fang and Oosterlee (2008) reference 5.785155450 | $2\times10^{-8}$: the published value has ten significant digits and was itself computed numerically |
| Heston vs SciPy adaptive quadrature of an independent NumPy characteristic function | $10^{-9}$ |
| Heston with vanishing vol of vol vs Black-Scholes with the integrated variance | $10^{-5}$ (error of order $\sigma^2$) |
| QE Monte Carlo vs Fourier | 4 standard errors plus 0.01 for the discretisation bias at 50 steps per year |
| Monte Carlo reproducibility with 1 and 4 threads | bitwise equality |
| Crank-Nicolson European prices vs closed form (1,600 x 1,600) | $10^{-4}$; observed convergence order 2 (error ratio between 3.5 and 4.5 when the grid is doubled) |
| American put vs 20,000-step binomial tree | $5\times10^{-4}$ (tree error of order $10^{-4}$) |
| American put: policy iteration vs projected SOR, price and exercise boundary | $10^{-7}$; relative $10^{-6}$ (SOR stops at changes of $10^{-12}K$ a sweep) |
| Critical price on a 400-node grid vs a 12,800-node grid | on average 2% of the distance between nodes, at most 10% |
| Heston price gradient vs central differences of the SciPy reference | relative $10^{-5}$: truncation error of the differences |
| Calibration round trip on noise-free data | implied-volatility RMSE below $10^{-6}$; parameters to $10^{-3}$ |
| GARCH likelihood C++ vs pure Python | relative $10^{-11}$ |
| GARCH gradient vs central differences of the pure Python likelihood | relative $10^{-5}$, absolute $10^{-3}$ near zero |
| BFGS vs SciPy SLSQP maximum; BFGS vs Nelder-Mead on six windows | log-likelihood not lower by more than $10^{-4}$; by more than $10^{-6}$ |
| Parameter recovery on 20,000 simulated observations; standard errors vs the Hessian from the exact gradient | within 4 asymptotic standard errors; 1% |
| Rolling forecasts | no look-ahead: shocking a future return leaves earlier forecasts unchanged |
| VaR/ES formulas | known normal quantiles, Student-t ES by numerical integration, $Z_2 \approx 0$ under the true model |
| One-day forecasts of the four models: values recomputed by hand, with a large loss on the day of the forecast | relative $10^{-6}$; the loss does not enter |
| Kupiec, Christoffersen and joint tests vs hand calculations on short sequences of exceptions | relative $10^{-12}$ |
| Capital helpers | FRTB and Basel 2.5 multiplier tables; stressed window located on data with a known stressed year; capital charge takes the larger of the two terms |
| Unhedged option P&L equals premium minus discounted payoff, path by path | relative $10^{-12}$ |
| Daily hedge at the true volatility: unbiased, standard deviation vs Kamal and Derman (1999) $\sqrt{\pi/4}\thinspace\text{vega}\thinspace\sigma/\sqrt{n}$ | mean within 4 standard errors; 10% (asymptotic formula) |
| Hedging error scales with the square root of the rebalancing interval | ratio within 10% of 2 when rebalancing every 4 days instead of daily |
| Selling above the true volatility and hedging at the true volatility locks in the premium difference | 4 standard errors plus $2\times10^{-5}$ |
| Transaction costs: P&L difference equals the reported costs path by path | relative $10^{-9}$ |
| GARCH-FHS with constant variance reproduces the variance of log returns; reproducibility across threads | 3%; bitwise equality |
| Option desk: strike at the forward, fair volatility vs the variance recursion, Heston parameters vs the moments of the conditional variances, P&L vs a separate simulation | relative $10^{-6}$ to $10^{-15}$ |
| Nelson-Siegel loadings: limits at zero and infinite maturity, short end to second order ($1 - x/2$, computed with `expm1`), curvature peak at 30 months with the Diebold-Li decay | $10^{-15}$ and $10^{-3}$; 0.1 month |
| Cross-sectional fit recovers exact factors from noise-free curves | $10^{-10}$ |
| Kalman log-likelihood (NumPy and C++) vs the joint Gaussian density of all observations | relative $10^{-10}$: the prediction-error decomposition is exact |
| C++ vs NumPy filter with missing values: log-likelihood, filtered and predicted states | relative $10^{-11}$, absolute $10^{-10}$ |
| Exact gradient of the state-space likelihood vs central differences of the NumPy filter, with missing values | relative $10^{-5}$, absolute $10^{-4}$ near zero |
| Maximum likelihood on 500 simulated months: decay, autoregressive coefficients, measurement error (free and common); convergence diagnostic and estimates unchanged when the data are perturbed by $10^{-12}$ | 5%; within 4 standard errors and 0.05; 20% (10% with a common variance); $10^{-4}$ |
| Recursive forecasts (two-step and state space) | no look-ahead: forecasts made before a change in the yields do not move, even when the estimation is of the month before |
| Two-step forecasts of factors that follow a line | exact, $10^{-9}$ |
| Diebold-Mariano statistic at horizons 1 and 3 vs the direct formula | relative $10^{-12}$ and $10^{-6}$ |
| BCBS scenarios and EBA floor at known maturities; zero-coupon EVE change with and without the floor | exact values; relative $10^{-12}$ |
| Mortgage pool: no prepayment equals the annuity; any prepayment rate repays the notional and is worth par at the loan rate | relative $10^{-12}$ |
| Par swap worth zero on the base curve; payer swap gains when rates rise; NII by repricing gap vs hand calculation | $10^{-10}$; sign; exact |
| Bank book: balance sheet balances, floating items at par, EVE by position adds up, swap effects linear in notional | relative $10^{-9}$ to $10^{-12}$ |
| Hedge optimisation: minimax value equals the worst scenario, larger feasible sets never do worse, NII limit respected | $10^{-6}$ |

The notebooks repeat the main validations on the data used (for example the convergence study of Crank-Nicolson and the bias study of the QE scheme).

## C++ unit tests and sanitizers

**Tests.** The engines are header-only, so [`cpp/CMakeLists.txt`](cpp/CMakeLists.txt) also compiles them without Python. It uses `-Wall -Wextra -Wpedantic -Wshadow -Wold-style-cast -Wnull-dereference -Wdouble-promotion -Werror` (`/W4 /WX` with MSVC) and bounds-checked standard containers outside Release builds. [`cpp/tests/test_core.cpp`](cpp/tests/test_core.cpp) runs 1,396 checks without any test framework. The Python suite compares the engines with independent NumPy and SciPy implementations; these tests add published values, exact identities, thread invariance and argument validation on the C++ code alone:

| Check | Tolerance |
| :--- | :--- |
| SplitMix64 and xoshiro256** against the published reference outputs | exact |
| Uniform, normal and gamma variates: range, mean, variance, 5% two-sided tail frequency | 4 standard errors |
| `parallel_for`: same result for 1, 3 and 8 threads; an exception in a task is rethrown | exact |
| Black-Scholes against Hull (10.4506; Example 15.6: 4.76 and 0.81) | half a unit in the last published digit |
| Put-call parity, parity of the Greeks, Greeks as central differences of the price, no-arbitrage bounds, zero volatility and zero time | $10^{-12}S$; $10^{-6}$ (second-order truncation error) |
| Implied volatility: repricing on 90 cases, volatility where the vega exceeds $10^{-3}$, NaN outside the no-arbitrage bounds | $10^{-11}$; $10^{-7}$; exact |
| Crank-Nicolson (400 x 400) price, delta and gamma vs closed form; error cut at least 16 times from 100 to 400 nodes | $10^{-4}$, $5\times10^{-5}$, $10^{-6}$ |
| American put vs a Cox-Ross-Rubinstein tree (mean of 4,000 and 4,001 steps); value above the payoff; exercise boundary below the strike and monotone in maturity; American call without dividends equals the European | $2\times10^{-4}$; exact; $10^{-6}$ |
| Policy iteration vs projected SOR on whole grids, including negative rates where the exercise region has two boundaries (Battauz, De Donno and Sbuelz, 2015) | $10^{-8}K$ |
| Critical price of long-dated options vs the closed form of perpetual options (Merton, 1973) | 1% of the grid step |
| Heston characteristic function: $\varphi(0)=1$, martingale $\varphi(-i)=e^{(r-q)T}$, conjugate symmetry; 16-point Gauss-Legendre exact to degree 31 | $10^{-13}$; $10^{-14}$ |
| Heston vs Fang and Oosterlee (2008) 5.785155450; vs 25-digit arbitrary-precision integration, including slowly decaying transforms; vanishing vol of vol vs Black-Scholes; bounds; parameter validation | $2\times10^{-8}$; $10^{-12}$; $10^{-5}$; exact |
| Heston surface with mixed maturities vs options priced one by one; price gradient vs differences | $10^{-12}$; $10^{-7}$ |
| QE Monte Carlo vs Fourier (calls, puts, forward); put-call parity of the estimates; 1 vs 5 threads | 4 standard errors plus 0.01; $10^{-9}$; bitwise |
| $\ln\Gamma$ vs `std::lgamma` and its derivative; BFGS and Nelder-Mead on the Rosenbrock function; BFGS with infinite values outside the domain | $10^{-12}$; $10^{-6}$ and $10^{-5}$; $10^{-6}$ |
| GARCH likelihood with constant variance and with the GJR recursion written out; Student-t tending to the normal; reparametrisation round trip | $10^{-9}$; $10^{-3}$; $10^{-14}$ |
| GARCH gradient vs differences of the likelihood, for the four specifications | relative $10^{-6}$ |
| GJR-GARCH-t fit on 4,000 simulated returns: likelihood at least as high as at the true parameters; persistence, $\beta$, $\gamma$, $\nu$; same maximum as Nelder-Mead with a third of the evaluations or fewer | exact; 0.03, 0.05, 0.05, 3; $10^{-6}$ |
| Rolling GARCH forecasts: 1 vs 4 threads; a forecast recomputed step by step (variance, VaR and expected shortfall); expected shortfall above VaR; VaR falls with the tail probability; argument validation | bitwise; $10^{-12}$; exact |
| Delta hedging: unhedged mean P&L zero at the true volatility; daily hedge cuts the standard deviation below 15%; weekly vs daily ratio near $\sqrt{5}$; P&L falls by exactly the reported costs, path by path; Heston and GARCH-FHS dynamics identical for 1 and 3 threads | 4 standard errors; ratio in (1.9, 2.6); $10^{-10}$; bitwise |
| Nelson-Siegel loadings at one month and 1,000 years | $10^{-13}$ |
| Kalman filter (Woodbury form) vs a dense Kalman filter with missing values and an empty date: log-likelihood and filtered states; a non-positive-definite prior gives $-\infty$; argument validation | relative $10^{-9}$; $10^{-10}$; exact |
| Score of the state-space model vs differences of the likelihood in all its parameters ($\lambda$, $\mu$, $A$, $Q$, $P_0$, $h$) | relative $10^{-6}$ |

**Mutation check.** Deliberate bugs were injected one at a time, 17 in the engines and 123 in the Python package, and each makes the tests fail:

- **Options:** the sign of the interest term in the call theta; no early exercise in policy iteration; an exercise region that can only grow; projected SOR without the constraint; a wrong sign in the Heston derivative with respect to $\rho$; the Fourier integral stopped too early.
- **Hedging:** transaction costs not charged to the hedger's cash; the hedge ratio without the carry.
- **GARCH:** the leverage term applied after positive shocks, separately in the likelihood, the gradient, the simulator and the forecast filter; the gradient without the dependence of the starting variance on the mean; the expected shortfall replaced by the VaR.
- **State-space model:** the covariance update skipped; the score without the lag covariance of the smoothed factors, or without the initial state.
- **Interest rates (Python):** forecasts that see the next month, a VAR without a constant, a prepayment rate that is not compounded, a floor above the observed rates, liabilities taken for assets, swaps that reprice too late, a hedge that ignores the penalty or the history.
- **Market risk (Python):** a forecast that knows the day, simple instead of logarithmic returns, a test with the wrong degrees of freedom, a period of stress that starts a day early, ten days without the square root.
- **Options (Python):** an option struck at the spot, a volatility forecast one day late, P&L in the wrong currency, a wrong limit at the money, a calibration error measured on prices.
- **Data and notebooks (Python):** a missing currency or parameter accepted, holidays kept, a synthetic chart without its warning.

Two mutations that cannot change the results correctly pass: another variance for the Black-Scholes control variate, and a line search without the curvature condition.

**Sanitizers.** The same tests pass under two sanitizer builds:

- AddressSanitizer with UndefinedBehaviorSanitizer (`-DQE_SANITIZE=address,undefined`): out-of-bounds access, use after free, signed overflow and similar;
- ThreadSanitizer (`-DQE_SANITIZE=thread`): data races in the parallel Monte Carlo, hedging and rolling-GARCH loops.

CI runs both, plus GCC and Clang builds with warnings as errors.

## Performance

`core_bench` times the kernels on fixed inputs and prints a checksum of each result. Median times in milliseconds of the `Release` build (GCC 13, December 2026, 4 virtual cores), with one and four threads for the parallel kernels:

| Kernel | Problem | 1 thread | 4 threads |
| :--- | :--- | ---: | ---: |
| American put, policy iteration | 1,600 x 1,600 grid | 12.3 | |
| American put, projected SOR | 1,600 x 1,600 grid | 1,176 | |
| `heston_prices` | 78 options, 6 maturities | 0.46 | |
| `heston_prices` with gradient | 78 options, 6 maturities | 0.81 | |
| `heston_mc_qe` | 200,000 paths x 50 steps | 349 | 102 |
| `garch_fit`, BFGS from three starts | 1,000 returns, GJR-t | 1.2 | |
| `garch_fit`, Nelder-Mead | 1,000 returns, GJR-t | 10.1 | |
| `garch_rolling_forecast` | 3,000 forecasts, 600 fits | 753 | 193 |
| `simulate_hedge`, GBM | 100,000 paths x 126 days | 426 | 110 |
| `simulate_hedge`, Heston | 100,000 paths x 126 days | 847 | 203 |
| `simulate_hedge`, GARCH-FHS | 100,000 paths x 126 days | 349 | 97 |
| `dns_kalman_filter` | 256 months x 11 maturities | 0.035 | |
| `dns_score` (31 derivatives) | 256 months x 11 maturities | 0.070 | |

The exact gradients and the solvers described above replaced a derivative-free simplex, difference quotients and projected SOR in December 2026. On the same machine, through the Python interface and with four threads:

| Task | Before (ms) | After (ms) | Ratio |
| :--- | ---: | ---: | ---: |
| American put, 1,600 x 1,600 grid | 1,167 | 12.1 | 96 |
| Heston prices of a 78-option surface | 22.4 | 0.46 | 49 |
| Heston calibration on that surface | 1,930 | 15.5 | 124 |
| GJR-GARCH-t fit on 1,000 returns | 9.4 | 1.2 | 8 |
| 3,000 rolling GARCH forecasts | 1,743 | 207 | 8 |
| Hedge simulation under GBM, Heston and GARCH-FHS | 331, 416, 309 | 109, 199, 94 | 3.0, 2.1, 3.3 |
| Maximum likelihood of the yield-curve model, common variance | 1,623 | 85 | 19 |

CI runs the benchmark with small inputs (`--quick`) as a smoke test, without checking times.

## Continuous integration

[`.github/workflows/ci.yml`](../../.github/workflows/ci.yml) runs on every pull request and on pushes to `main`. It needs no credentials and downloads no market data. Its jobs:

1. **Layout and lint:** `ruff check` and `ruff format` with the settings of [`ruff.toml`](../../ruff.toml).
2. **Python:** the test suite, on Python 3.11 with the locked versions and on 3.10 and 3.12 with the newest allowed versions.
3. **C++:** the standalone tests and a short run of the benchmarks with GCC and Clang (warnings as errors), and with GCC under ASan/UBSan and under TSan.
4. **Notebooks:** every Python notebook executed offline on synthetic data. The job checks that the data cache stays empty, i.e. that synthetic mode does not touch the network.

## References

- Acerbi, C. and Szekely, B. (2014). Backtesting expected shortfall. *Risk*, December.
- Albrecher, H., Mayer, P., Schoutens, W. and Tistaert, J. (2007). The little Heston trap. *Wilmott Magazine*, January, 83-92.
- Andersen, L. (2008). Simple and efficient simulation of the Heston stochastic volatility model. *Journal of Computational Finance*, 11(3), 1-42.
- Andersen, L. B. G. and Piterbarg, V. V. (2010). *Interest Rate Modeling*, volume 1. Atlantic Financial Press.
- Barone-Adesi, G., Giannopoulos, K. and Vosper, L. (1999). VaR without correlations for portfolios of derivative securities. *Journal of Futures Markets*, 19(5), 583-602.
- Basel Committee on Banking Supervision (2016). Interest rate risk in the banking book. Standards, April 2016.
- Basel Committee on Banking Supervision (2019). Minimum capital requirements for market risk, MAR33 and MAR99.
- Battauz, A., De Donno, M. and Sbuelz, A. (2015). Real options and American derivatives: the double continuation region. *Management Science*, 61(5), 1094-1107.
- Blackman, D. and Vigna, S. (2021). Scrambled linear pseudorandom number generators. *ACM Transactions on Mathematical Software*, 47(4). Reference code in the public domain: https://prng.di.unimi.it/
- Bokanowski, O., Maroso, S. and Zidani, H. (2009). Some convergence results for Howard's algorithm. *SIAM Journal on Numerical Analysis*, 47(4), 3001-3026.
- Christoffersen, P. F. (1998). Evaluating interval forecasts. *International Economic Review*, 39(4), 841-862.
- Cui, Y., del Baño Rollin, S. and Germano, G. (2017). Full and fast calibration of the Heston stochastic volatility model. *European Journal of Operational Research*, 263(2), 625-638.
- Diebold, F. X. and Li, C. (2006). Forecasting the term structure of government bond yields. *Journal of Econometrics*, 130(2), 337-364.
- Diebold, F. X. and Mariano, R. S. (1995). Comparing predictive accuracy. *Journal of Business and Economic Statistics*, 13(3), 253-263.
- Diebold, F. X., Rudebusch, G. D. and Aruoba, S. B. (2006). The macroeconomy and the yield curve: a dynamic latent factor approach. *Journal of Econometrics*, 131(1-2), 309-338.
- European Banking Authority (2022). Guidelines on IRRBB and CSRBB (EBA/GL/2022/14) and regulatory technical standards on supervisory outlier tests (EBA/RTS/2022/10).
- Fang, F. and Oosterlee, C. W. (2008). A novel pricing method for European options based on Fourier-cosine series expansions. *SIAM Journal on Scientific Computing*, 31(2), 826-848.
- Garman, M. B. and Kohlhagen, S. W. (1983). Foreign currency option values. *Journal of International Money and Finance*, 2(3), 231-237.
- Glosten, L. R., Jagannathan, R. and Runkle, D. E. (1993). On the relation between the expected value and the volatility of the nominal excess return on stocks. *Journal of Finance*, 48(5), 1779-1801.
- Hager, W. W. and Zhang, H. (2005). A new conjugate gradient method with guaranteed descent and an efficient line search. *SIAM Journal on Optimization*, 16(1), 170-192.
- Harvey, D., Leybourne, S. and Newbold, P. (1997). Testing the equality of prediction mean squared errors. *International Journal of Forecasting*, 13(2), 281-291.
- Heston, S. L. (1993). A closed-form solution for options with stochastic volatility. *Review of Financial Studies*, 6(2), 327-343.
- Kamal, M. and Derman, E. (1999). When you cannot hedge continuously: the corrections of Black-Scholes. *Risk*, 12(1), 82-85.
- Koopman, S. J. and Shephard, N. (1992). Exact score for time series models in state space form. *Biometrika*, 79(4), 823-826.
- Kupiec, P. H. (1995). Techniques for verifying the accuracy of risk measurement models. *Journal of Derivatives*, 3(2), 73-84.
- Lagarias, J. C., Reeds, J. A., Wright, M. H. and Wright, P. E. (1998). Convergence properties of the Nelder-Mead simplex method in low dimensions. *SIAM Journal on Optimization*, 9(1), 112-147.
- Lewis, A. L. (2001). A simple option formula for general jump-diffusion and other exponential Lévy processes. SSRN working paper 282110.
- Lewis, A. S. and Overton, M. L. (2013). Nonsmooth optimization via quasi-Newton methods. *Mathematical Programming*, 141(1-2), 135-163.
- Litterman, R. and Scheinkman, J. (1991). Common factors affecting bond returns. *Journal of Fixed Income*, 1(1), 54-61.
- Marsaglia, G. and Tsang, W. W. (2000). A simple method for generating gamma variables. *ACM Transactions on Mathematical Software*, 26(3), 363-372.
- McNeil, A. J., Frey, R. and Embrechts, P. (2015). *Quantitative Risk Management*, revised edition. Princeton University Press.
- Merton, R. C. (1973). Theory of rational option pricing. *Bell Journal of Economics and Management Science*, 4(1), 141-183.
- Nelson, C. R. and Siegel, A. F. (1987). Parsimonious modeling of yield curves. *Journal of Business*, 60(4), 473-489.
- Nocedal, J. and Wright, S. J. (2006). *Numerical Optimization*, second edition. Springer.
- Rannacher, R. (1984). Finite element solution of diffusion problems with irregular data. *Numerische Mathematik*, 43, 309-327.
- Reisinger, C. and Witte, J. H. (2012). On the use of policy iteration as an easy way of pricing American options. *SIAM Journal on Financial Mathematics*, 3(1), 459-478.
- Svensson, L. E. O. (1994). Estimating and interpreting forward interest rates: Sweden 1992-1994. NBER Working Paper 4871.
- European Central Bank: euro foreign exchange reference rates and euro area yield curves, https://www.ecb.europa.eu/stats/

</div>
