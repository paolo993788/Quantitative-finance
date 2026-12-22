// Monte Carlo simulation of the profit and loss of a dealer who sells a
// European option and delta-hedges it in discrete time.
//
// Conventions (Garman-Kohlhagen for currencies, Black-Scholes-Merton for
// assets with a yield): S is the price of one unit of the underlying in
// domestic currency, r_dom the domestic and r_for the foreign rate (or
// dividend yield), both continuously compounded.
//
// Trading rules for one short option:
//   t = 0: receive the premium priced at vol `sigma_price`, buy the
//          Black-Scholes delta computed at vol `sigma_hedge`;
//   every `rebalance_every` simulation steps: rebalance to the new delta;
//   the cash account accrues at r_dom and the underlying position accrues
//   the foreign rate (units grow by exp(r_for dt));
//   every trade in the underlying pays `cost_rate` times its value;
//   at maturity: pay the option payoff and liquidate the hedge.
// rebalance_every = 0 means no hedge at all. The reported P&L is discounted
// to time 0 at r_dom.
//
// Real-world dynamics of the underlying (one simulation step = T / n_steps):
//   GBM:       d ln S = (mu - sigma^2 / 2) dt + sigma dW;
//   Heston:    Andersen (2008) QE scheme with drift mu;
//   GARCH-FHS: daily log returns r = mu_d + sigma_t z with z resampled from
//              standardised residuals and GJR-GARCH(1,1) variance, inputs
//              in percent as produced by the garch module (filtered
//              historical simulation, Barone-Adesi et al., 1999).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include "black_scholes.hpp"
#include "heston.hpp"
#include "parallel.hpp"
#include "random.hpp"

namespace qe {

enum class Dynamics { GBM, Heston, GarchFhs };

struct HedgeContract {
    double S0 = 1.0, K = 1.0, T = 1.0;
    double r_dom = 0.0, r_for = 0.0;
    bool is_call = true;
    double sigma_price = 0.1;  // volatility used to price the option sold
    double sigma_hedge = 0.1;  // volatility used to compute the hedge ratio
    int n_steps = 252;
    int rebalance_every = 1;   // 0 = unhedged
    double cost_rate = 0.0;    // proportional cost per unit of value traded
};

struct HedgeDynamics {
    Dynamics kind = Dynamics::GBM;
    double mu = 0.0;                 // real-world drift (GBM, Heston), per year
    double sigma = 0.1;              // GBM volatility
    HestonParams heston{0.01, 1.0, 0.01, 0.1, 0.0};
    // GARCH-FHS (percent units, daily): mean, omega, alpha, gamma, beta, initial variance.
    double g_mu = 0.0, g_omega = 0.0, g_alpha = 0.0, g_gamma = 0.0, g_beta = 0.0, g_var0 = 0.0;
    std::vector<double> residuals;   // standardised residuals to resample
};

struct HedgeResult {
    std::vector<double> pnl;          // discounted P&L of the short option position
    std::vector<double> costs;        // discounted transaction costs (included in pnl)
    std::vector<double> final_spot;
    double premium = 0.0;             // option value at sigma_price
};

inline double bs_delta(double S, double K, double tau, double r, double q, double sigma, bool is_call) {
    if (tau <= 0.0) return is_call ? (S > K ? 1.0 : 0.0) : (S < K ? -1.0 : 0.0);
    return bs_price_greeks(S, K, tau, r, q, sigma, is_call).delta;
}

// A date of the hedge (inception, rebalancing or maturity) with everything in the Black-Scholes delta that does not
// depend on the spot: delta = weight N((x + shift) / sd) with x = ln(S / S0), and the signs of x and of the weight
// reversed for puts.
struct HedgeDate {
    int steps = 0;                             // simulation steps since the previous date
    double shift = 0.0, sd = 0.0, weight = 0.0;
    double grow_cash = 1.0, grow_units = 1.0;  // accrual since the previous date
    double discount = 1.0;                     // to time 0, at the domestic rate

    double delta(double x) const {
        const double distance = std::copysign(1.0, weight) * (x + shift);
        if (sd < 1e-14) return distance > 0.0 ? weight : 0.0;  // the payoff is known
        return weight * norm_cdf(distance / sd);
    }
};

inline std::vector<HedgeDate> hedge_dates(const HedgeContract& c) {
    const double dt = c.T / c.n_steps, moneyness = std::log(c.S0 / c.K);
    const double carry = c.r_dom - c.r_for + 0.5 * c.sigma_hedge * c.sigma_hedge;
    const int every = c.rebalance_every > 0 ? c.rebalance_every : c.n_steps;
    std::vector<HedgeDate> dates;
    for (int step = 0, previous = 0;; previous = step, step = std::min(step + every, c.n_steps)) {
        const double elapsed = (step - previous) * dt, tau = std::max(c.T - step * dt, 0.0);
        dates.push_back({step - previous, moneyness + carry * tau, c.sigma_hedge * std::sqrt(tau),
                         (c.is_call ? 1.0 : -1.0) * std::exp(-c.r_for * tau), std::exp(c.r_dom * elapsed),
                         std::exp(c.r_for * elapsed), std::exp(-c.r_dom * step * dt)});
        if (step == c.n_steps) return dates;
    }
}

// Real-world dynamics: `next` advances the state by one simulation step and returns the log return.
struct GbmPath {
    double drift, vol;

    double next(Xoshiro256& rng) { return drift + vol * rng.normal(); }
};

struct HestonPath {
    HestonQeStep step;
    double drift, v;

    double next(Xoshiro256& rng) { return drift + step(v, rng); }
};

struct GarchFhsPath {
    const HedgeDynamics* d;
    double var;  // percent^2

    double next(Xoshiro256& rng) {
        const std::vector<double>& z = d->residuals;
        const std::size_t i = std::min(static_cast<std::size_t>(rng.uniform() * static_cast<double>(z.size())), z.size() - 1);
        const double e = std::sqrt(var) * z[i];  // percent
        var = d->g_omega + (d->g_alpha + (e < 0.0 ? d->g_gamma : 0.0)) * e * e + d->g_beta * var;
        return (d->g_mu + e) / 100.0;
    }
};

// Simulates paths first, ..., last - 1 from the common initial state `start` and stores their results.
template <class Path>
void hedge_paths(const HedgeContract& c, const std::vector<HedgeDate>& dates, const Path& start, Xoshiro256& rng,
                 std::size_t first, std::size_t last, HedgeResult& res) {
    const bool hedged = c.rebalance_every > 0;
    for (std::size_t p = first; p < last; ++p) {
        Path path = start;
        double x = 0.0, S = c.S0;  // x = ln(S / S0)
        double units = hedged ? dates.front().delta(x) : 0.0;
        double total_cost = c.cost_rate * std::abs(units) * S;
        double cash = res.premium - units * S - total_cost;
        for (std::size_t k = 1; k < dates.size(); ++k) {
            const HedgeDate& date = dates[k];
            for (int step = 0; step < date.steps; ++step) x += path.next(rng);
            S = c.S0 * std::exp(x);
            cash *= date.grow_cash;
            units *= date.grow_units;
            if (k + 1 == dates.size()) break;  // maturity: settled below
            const double target = date.delta(x), trade = target - units;
            const double cost = c.cost_rate * std::abs(trade) * S;
            cash -= trade * S + cost;
            total_cost += cost * date.discount;
            units = target;
        }
        const double payoff = c.is_call ? std::max(S - c.K, 0.0) : std::max(c.K - S, 0.0);
        const double liquidation = c.cost_rate * std::abs(units) * S, discount = dates.back().discount;
        res.pnl[p] = (cash + units * S - liquidation - payoff) * discount;
        res.costs[p] = total_cost + liquidation * discount;
        res.final_spot[p] = S;
    }
}

// Paths are simulated in blocks of 1024, each with its own random stream, so the results do not depend on the number of
// threads.
inline HedgeResult simulate_hedge(const HedgeContract& c, const HedgeDynamics& d, long long n_paths, std::uint64_t seed,
                                  int n_threads = 0) {
    if (c.n_steps < 1 || n_paths < 1 || c.T <= 0.0 || c.S0 <= 0.0 || c.K <= 0.0 || c.rebalance_every < 0 || c.cost_rate < 0.0)
        throw std::invalid_argument("invalid hedging contract");
    if (d.kind == Dynamics::Heston) d.heston.validate();
    if (d.kind == Dynamics::GarchFhs && (d.residuals.empty() || !(d.g_var0 > 0.0)))
        throw std::invalid_argument("GARCH-FHS needs residuals and a positive initial variance");

    HedgeResult res;
    res.premium = bs_price(c.S0, c.K, c.T, c.r_dom, c.r_for, c.sigma_price, c.is_call);
    const std::size_t n = static_cast<std::size_t>(n_paths), block = 1024;
    res.pnl.assign(n, 0.0);
    res.costs.assign(n, 0.0);
    res.final_spot.assign(n, 0.0);

    const double dt = c.T / c.n_steps;
    const std::vector<HedgeDate> dates = hedge_dates(c);
    const auto run = [&](const auto& start) {
        parallel_for((n + block - 1) / block, n_threads, [&](std::size_t b) {
            Xoshiro256 rng(seed, b);
            hedge_paths(c, dates, start, rng, b * block, std::min(n, (b + 1) * block), res);
        });
    };
    if (d.kind == Dynamics::GBM) run(GbmPath{(d.mu - 0.5 * d.sigma * d.sigma) * dt, d.sigma * std::sqrt(dt)});
    else if (d.kind == Dynamics::Heston) run(HestonPath{HestonQeStep(d.heston, dt), d.mu * dt, d.heston.v0});
    else run(GarchFhsPath{&d, d.g_var0});
    return res;
}

}  // namespace qe
