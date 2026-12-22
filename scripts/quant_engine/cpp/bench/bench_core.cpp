// Micro-benchmarks of the C++ engines at the sizes used by the notebooks.
//
//   core_bench           full sizes, 5 repeats per kernel (build with CMAKE_BUILD_TYPE=Release)
//   core_bench --quick   small sizes, 1 repeat (a smoke test for CI; the timings are not meaningful)
//
// Each kernel is timed with std::chrono::steady_clock and the median of the repeats is reported, on one thread and
// on all hardware threads where the kernel is parallel. The inputs are simulated with fixed seeds. A checksum of each
// result is printed so that the work cannot be optimised away and runs can be compared.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "finite_difference.hpp"
#include "garch.hpp"
#include "hedging.hpp"
#include "heston.hpp"
#include "parallel.hpp"
#include "random.hpp"
#include "term_structure.hpp"

namespace {

double median_ms(int repeats, const std::function<double()>& run, double& checksum) {
    std::vector<double> ms;
    for (int r = 0; r < repeats; ++r) {
        const auto start = std::chrono::steady_clock::now();
        checksum = run();
        const auto stop = std::chrono::steady_clock::now();
        ms.push_back(std::chrono::duration<double, std::milli>(stop - start).count());
    }
    std::sort(ms.begin(), ms.end());
    return ms[ms.size() / 2];
}

void row(const char* kernel, const std::string& size, int threads, double ms, double checksum) {
    std::printf("| %-28s | %-44s | %7d | %10.3f | %+.6e |\n", kernel, size.c_str(), threads, ms, checksum);
}

double sum(const std::vector<double>& x) {
    double s = 0.0;
    for (double v : x) s += v;
    return s;
}

}  // namespace

int main(int argc, char** argv) {
    const bool quick = argc > 1 && std::strcmp(argv[1], "--quick") == 0;
    const int repeats = quick ? 1 : 5;
    const int all = qe::resolve_threads(0);
    const std::vector<int> thread_counts = all > 1 ? std::vector<int>{1, all} : std::vector<int>{1};
    std::printf("hardware threads: %u; %s\n\n", std::thread::hardware_concurrency(), quick ? "quick mode" : "full sizes");
    std::printf("| %-28s | %-44s | %7s | %10s | %-13s |\n", "kernel", "size", "threads", "median ms", "checksum");
    std::printf("|%s|%s|%s|%s|%s|\n", std::string(30, '-').c_str(), std::string(46, '-').c_str(),
                std::string(9, '-').c_str(), std::string(12, '-').c_str(), std::string(15, '-').c_str());
    double checksum = 0.0, ms = 0.0;

    // American put on the grid of the pricing notebook, with both solvers of the complementarity problem.
    const int grid = quick ? 50 : 1600;
    const std::string grid_size = std::to_string(grid) + " x " + std::to_string(grid) + " grid";
    for (auto solver : {qe::AmericanSolver::PolicyIteration, qe::AmericanSolver::Psor}) {
        const bool policy = solver == qe::AmericanSolver::PolicyIteration;
        ms = median_ms(policy ? repeats : std::min(repeats, 3), [&] {
            return qe::bs_finite_difference(100, 100, 1.0, 0.05, 0.0, 0.2, false, true, grid, grid, 5.0, 2, solver).price;
        }, checksum);
        row(policy ? "american put, policy" : "american put, PSOR", grid_size, 1, ms, checksum);
    }

    // Heston surface of the calibration notebook: 6 maturities x 13 strikes, prices alone and with the gradient.
    const qe::HestonParams heston{0.04, 1.5, 0.05, 0.5, -0.6};
    std::vector<double> K, T, r;
    for (double maturity : {1.0 / 12.0, 0.25, 0.5, 1.0, 1.5, 2.0})
        for (int j = 0; j < 13; ++j) {
            K.push_back(70.0 + 5.0 * j);
            T.push_back(maturity);
            r.push_back(0.02);
        }
    for (bool gradient : {false, true}) {
        ms = median_ms(repeats, [&] {
            const qe::HestonPrices res = qe::heston_prices(100.0, K, T, r, 0.0, heston, true, gradient);
            return sum(res.price) + sum(res.gradient);
        }, checksum);
        row(gradient ? "heston prices and gradient" : "heston prices", "78 options, 6 maturities", 1, ms, checksum);
    }
    const long long mc_paths = quick ? 2000 : 200000;
    for (int threads : thread_counts) {
        ms = median_ms(repeats, [&] {
            return sum(qe::heston_mc_qe(100.0, {90.0, 100.0, 110.0}, 1.0, 0.02, 0.0, heston, 50, mc_paths, 7, threads).call);
        }, checksum);
        row("heston_mc_qe", std::to_string(mc_paths) + " paths x 50 steps", threads, ms, checksum);
    }

    // GJR-GARCH with Student-t errors: one fit of the rolling window and the backtest of one currency.
    qe::GarchParams p;
    p.omega = 0.01;
    p.alpha = 0.04;
    p.gamma = 0.03;
    p.beta = 0.93;
    p.nu = 7.0;
    const qe::GarchSpec spec{true, true};
    const std::vector<double> returns = qe::garch_simulate(p, spec, quick ? 1050 : 4000, 5);
    ms = median_ms(repeats, [&] { return qe::garch_fit(returns.data(), 1000, spec).nll; }, checksum);
    row("garch_fit, BFGS", "1,000 returns", 1, ms, checksum);
    ms = median_ms(repeats, [&] { return qe::garch_fit_nelder_mead(returns.data(), 1000, spec).nll; }, checksum);
    row("garch_fit, Nelder-Mead", "1,000 returns", 1, ms, checksum);
    for (int threads : thread_counts) {
        ms = median_ms(repeats, [&] {
            return sum(qe::garch_rolling_forecast(returns, 1000, 5, spec, {0.01, 0.025}, threads).sigma);
        }, checksum);
        row("garch_rolling_forecast", std::to_string(returns.size() - 1000) + " forecasts, refit every 5", threads, ms, checksum);
    }

    // Hedging experiment: six-month option, daily steps and rebalancing.
    qe::HedgeContract contract;
    contract.S0 = contract.K = 100.0;
    contract.T = 0.5;
    contract.r_dom = 0.03;
    contract.r_for = 0.01;
    contract.sigma_price = contract.sigma_hedge = 0.2;
    contract.n_steps = 126;
    contract.cost_rate = 0.0001;
    qe::HedgeDynamics dynamics[3];
    dynamics[0].sigma = 0.2;
    dynamics[1].kind = qe::Dynamics::Heston;
    dynamics[1].heston = heston;
    dynamics[2].kind = qe::Dynamics::GarchFhs;
    dynamics[2].g_omega = 0.01;
    dynamics[2].g_alpha = 0.04;
    dynamics[2].g_gamma = 0.03;
    dynamics[2].g_beta = 0.93;
    dynamics[2].g_var0 = 1.0;
    dynamics[2].residuals.assign(returns.begin(), returns.begin() + 1000);
    const char* names[3] = {"simulate_hedge, GBM", "simulate_hedge, Heston", "simulate_hedge, GARCH-FHS"};
    const long long hedge_paths = quick ? 1000 : 100000;
    for (int k = 0; k < 3; ++k)
        for (int threads : thread_counts) {
            ms = median_ms(repeats, [&] { return sum(qe::simulate_hedge(contract, dynamics[k], hedge_paths, 3, threads).pnl); },
                           checksum);
            row(names[k], std::to_string(hedge_paths) + " paths x 126 days", threads, ms, checksum);
        }

    // Dynamic Nelson-Siegel model: 256 months x 11 maturities, likelihood and exact score.
    const std::size_t months = quick ? 40 : 256;
    const std::vector<double> maturities = {0.25, 0.5, 1, 2, 3, 5, 7, 10, 15, 20, 30}, h(maturities.size(), 0.05);
    const std::vector<double> mu = {3.0, -1.5, 0.5}, A = {0.98, 0, 0, 0, 0.95, 0, 0, 0, 0.9}, Q = {0.04, 0, 0, 0, 0.06, 0, 0, 0, 0.2};
    const std::vector<double> P0 = {1.0, 0, 0, 0, 0.6, 0, 0, 0, 1.0}, L = qe::ns_loadings(maturities, 0.6);
    std::vector<double> yields;
    qe::Xoshiro256 rng(9);
    double f[3] = {mu[0], mu[1], mu[2]};
    for (std::size_t t = 0; t < months; ++t) {
        for (std::size_t i = 0; i < 3; ++i) f[i] = mu[i] + A[i * 4] * (f[i] - mu[i]) + std::sqrt(Q[i * 4]) * rng.normal();
        for (std::size_t i = 0; i < maturities.size(); ++i)
            yields.push_back(L[i * 3] * f[0] + L[i * 3 + 1] * f[1] + L[i * 3 + 2] * f[2] + 0.05 * rng.normal());
    }
    const std::string panel = std::to_string(months) + " dates x 11 maturities";
    ms = median_ms(repeats, [&] {
        return qe::dns_kalman_filter(yields, months, maturities.size(), maturities, 0.6, mu, A, Q, h, P0, false).loglik;
    }, checksum);
    row("dns_kalman_filter", panel, 1, ms, checksum);
    ms = median_ms(repeats, [&] {
        const qe::DnsScore score = qe::dns_score(yields, months, maturities.size(), maturities, 0.6, mu, A, Q, h, P0);
        return score.loglik + score.lam;
    }, checksum);
    row("dns_score (31 derivatives)", panel, 1, ms, checksum);
    return 0;
}
