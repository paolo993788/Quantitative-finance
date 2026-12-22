// GARCH(1,1) and GJR-GARCH(1,1) (Glosten, Jagannathan and Runkle, 1993)
// with Gaussian or standardised Student-t innovations:
//   r_t = mu + e_t,  e_t = sigma_t z_t,
//   sigma_t^2 = omega + (alpha + gamma 1{e_{t-1} < 0}) e_{t-1}^2 + beta sigma_{t-1}^2.
// The recursion is initialised with the sample variance of e_t (backcast).
//
// Parameters are estimated by maximum likelihood. The exact gradient costs one backward pass over the sample
// (`garch_nll_gradient`) and BFGS minimises the negative log-likelihood in unconstrained coordinates that enforce
// omega > 0, alpha > 0, beta > 0, alpha + gamma > 0 and covariance stationarity (alpha + gamma / 2 + beta < 1) by
// construction. The leverage coefficient gamma may be negative ("inverse leverage", common for exchange rates).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "optimize.hpp"
#include "parallel.hpp"
#include "random.hpp"

namespace qe {

struct GarchSpec {
    bool gjr = true;        // include the leverage term gamma
    bool student_t = true;  // standardised Student-t instead of Gaussian innovations
};

struct GarchParams {
    double mu = 0.0;
    double omega = 0.0;
    double alpha = 0.0;
    double gamma = 0.0;
    double beta = 0.0;
    double nu = 0.0;  // degrees of freedom (Student-t only)

    double persistence() const { return alpha + 0.5 * gamma + beta; }
};

// ln Gamma(x) for x > 0: recurrence up to x >= 15, then the Stirling series.
// Implemented here because std::lgamma may write the global `signgam` and is
// therefore not guaranteed to be thread safe.
inline double log_gamma(double x) {
    double shift = 0.0;
    while (x < 15.0) {
        shift -= std::log(x);
        x += 1.0;
    }
    const double x2 = 1.0 / (x * x);
    const double series = (1.0 / x) * (1.0 / 12.0 - x2 * (1.0 / 360.0 - x2 * (1.0 / 1260.0 - x2 / 1680.0)));
    return (x - 0.5) * std::log(x) - x + 0.91893853320467274178 + series + shift;
}

// Conditional variances of dates 1..n (written to `sigma2` when not null) and the one-step-ahead forecast (returned).
inline double garch_filter(const double* r, std::size_t n, const GarchParams& p, const GarchSpec& spec, double* sigma2) {
    double backcast = 0.0;
    for (std::size_t t = 0; t < n; ++t) backcast += (r[t] - p.mu) * (r[t] - p.mu);
    const double gamma = spec.gjr ? p.gamma : 0.0;
    double s2 = backcast / static_cast<double>(n);
    for (std::size_t t = 0; t < n; ++t) {
        if (sigma2) sigma2[t] = s2;
        const double e = r[t] - p.mu;
        s2 = p.omega + (p.alpha + (e < 0.0 ? gamma : 0.0)) * e * e + p.beta * s2;
    }
    return s2;
}

// Negative log-likelihood. If sigma2_out is not null it receives n + 1
// conditional variances; the last one is the one-step-ahead forecast.
inline double garch_nll(const double* r, std::size_t n, const GarchParams& p, const GarchSpec& spec,
                        double* sigma2_out = nullptr) {
    if (n < 2) throw std::invalid_argument("need at least two observations");
    double backcast = 0.0;
    for (std::size_t t = 0; t < n; ++t) backcast += (r[t] - p.mu) * (r[t] - p.mu);
    backcast /= static_cast<double>(n);
    const double gamma = spec.gjr ? p.gamma : 0.0;
    double t_const = 0.0;
    if (spec.student_t) {
        if (!(p.nu > 2.0)) return 1e300;
        t_const = log_gamma(0.5 * (p.nu + 1.0)) - log_gamma(0.5 * p.nu) - 0.5 * std::log(3.14159265358979323846 * (p.nu - 2.0));
    }
    const double log_2pi = 1.83787706640934548356;
    double s2 = backcast;
    double nll = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
        if (!(s2 > 0.0) || !std::isfinite(s2)) return 1e300;
        if (sigma2_out) sigma2_out[t] = s2;
        const double e = r[t] - p.mu;
        if (spec.student_t) {
            nll -= t_const - 0.5 * std::log(s2) - 0.5 * (p.nu + 1.0) * std::log1p(e * e / ((p.nu - 2.0) * s2));
        } else {
            nll += 0.5 * (log_2pi + std::log(s2) + e * e / s2);
        }
        s2 = p.omega + (p.alpha + (e < 0.0 ? gamma : 0.0)) * e * e + p.beta * s2;
    }
    if (sigma2_out) sigma2_out[n] = s2;
    return nll;
}

// Derivative of `log_gamma`: recurrence up to x >= 15, then the asymptotic series.
inline double digamma(double x) {
    double shift = 0.0;
    while (x < 15.0) {
        shift -= 1.0 / x;
        x += 1.0;
    }
    const double x2 = 1.0 / (x * x);
    return shift + std::log(x) - 0.5 / x - x2 * (1.0 / 12.0 - x2 * (1.0 / 120.0 - x2 * (1.0 / 252.0 - x2 * (1.0 / 240.0 - x2 / 132.0))));
}

// Working arrays of `garch_nll_gradient`, reused across the evaluations of a fit.
struct GarchWorkspace {
    std::vector<double> e, s2, dl_ds, dl_de;
};

// Negative log-likelihood and its gradient with respect to (mu, omega, alpha, gamma, beta, nu), in this order.
//
// With l_t the contribution of date t and s_{t+1} = omega + (alpha + gamma 1{e_t < 0}) e_t^2 + beta s_t, the adjoint
// recursion lambda_t = dl_t/ds_t + beta lambda_{t+1}, lambda_n = 0, gives every derivative in one backward pass: the
// derivatives with respect to omega, alpha, gamma and beta are the sums of lambda_{t+1} times 1, e_t^2,
// 1{e_t < 0} e_t^2 and s_t. The sums of logarithms are taken over products of eight terms.
inline double garch_nll_gradient(const double* r, std::size_t n, const GarchParams& p, const GarchSpec& spec,
                                 double* gradient, GarchWorkspace& w) {
    if (n < 2) throw std::invalid_argument("need at least two observations");
    std::fill(gradient, gradient + 6, 0.0);
    if (spec.student_t && !(p.nu > 2.0)) return 1e300;
    w.e.resize(n);
    w.s2.resize(n);
    w.dl_ds.resize(n);
    w.dl_de.resize(n);
    double sum_e = 0.0, backcast = 0.0;
    for (std::size_t t = 0; t < n; ++t) {
        const double e = r[t] - p.mu;
        w.e[t] = e;
        sum_e += e;
        backcast += e * e;
    }
    const double count = static_cast<double>(n);
    backcast /= count;
    const double gamma = spec.gjr ? p.gamma : 0.0;
    double s2 = backcast;
    for (std::size_t t = 0; t < n; ++t) {
        if (!(s2 > 0.0) || !std::isfinite(s2)) return 1e300;
        w.s2[t] = s2;
        const double e = w.e[t];
        s2 = p.omega + (p.alpha + (e < 0.0 ? gamma : 0.0)) * e * e + p.beta * s2;
    }

    double nll, log_s2 = 0.0, product_s2 = 1.0;
    if (spec.student_t) {
        const double a = p.nu - 2.0, b = p.nu + 1.0;
        double log_tail = 0.0, product_tail = 1.0, tail_share = 0.0;
        for (std::size_t t = 0; t < n; ++t) {
            const double inv_s2 = 1.0 / w.s2[t], q = w.e[t] * w.e[t] * inv_s2, inv = 1.0 / (a + q);
            w.dl_ds[t] = 0.5 * inv_s2 * (1.0 - b * q * inv);
            w.dl_de[t] = b * w.e[t] * inv_s2 * inv;
            tail_share += q * inv;
            product_s2 *= w.s2[t];
            product_tail *= 1.0 + q / a;
            if (t % 8 == 7 || t + 1 == n) {
                log_s2 += std::log(product_s2);
                log_tail += std::log(product_tail);
                product_s2 = product_tail = 1.0;
            }
        }
        const double t_const = log_gamma(0.5 * b) - log_gamma(0.5 * p.nu) - 0.5 * std::log(3.14159265358979323846 * a);
        nll = -count * t_const + 0.5 * log_s2 + 0.5 * b * log_tail;
        gradient[5] = -count * (0.5 * digamma(0.5 * b) - 0.5 * digamma(0.5 * p.nu) - 0.5 / a) + 0.5 * log_tail - 0.5 * b / a * tail_share;
    } else {
        double sum_q = 0.0;
        for (std::size_t t = 0; t < n; ++t) {
            const double inv_s2 = 1.0 / w.s2[t], q = w.e[t] * w.e[t] * inv_s2;
            w.dl_ds[t] = 0.5 * inv_s2 * (1.0 - q);
            w.dl_de[t] = w.e[t] * inv_s2;
            sum_q += q;
            product_s2 *= w.s2[t];
            if (t % 8 == 7 || t + 1 == n) {
                log_s2 += std::log(product_s2);
                product_s2 = 1.0;
            }
        }
        nll = 0.5 * (count * 1.83787706640934548356 + log_s2 + sum_q);
    }

    double lambda = 0.0;  // lambda_{t+1}
    double d_mu = 0.0, d_omega = 0.0, d_alpha = 0.0, d_gamma = 0.0, d_beta = 0.0;
    for (std::size_t t = n; t-- > 0;) {
        const double e = w.e[t], le = lambda * e;
        const bool negative = e < 0.0;
        d_mu -= w.dl_de[t] + 2.0 * (p.alpha + (negative ? gamma : 0.0)) * le;
        d_omega += lambda;
        d_alpha += le * e;
        d_gamma += negative ? le * e : 0.0;
        d_beta += lambda * w.s2[t];
        lambda = w.dl_ds[t] + p.beta * lambda;
    }
    gradient[0] = d_mu - 2.0 * lambda * sum_e / count;  // the backcast depends on mu
    gradient[1] = d_omega;
    gradient[2] = d_alpha;
    gradient[3] = spec.gjr ? d_gamma : 0.0;
    gradient[4] = d_beta;
    return nll;
}

// Unconstrained coordinates of the estimation:
//   mu / scale, ln(omega / scale^2), ln(a / beta), ln(s / beta), [ln(a' / beta)], [ln(nu - 2)],
// where a and a' are the contributions of positive and negative shocks to the persistence (alpha / 2 and
// (alpha + gamma) / 2 with the leverage term, alpha alone without it) and s = 1 - persistence, less the margin below,
// is the slack of the stationarity constraint. Every boundary of the parameter space corresponds to one coordinate
// that tends to minus infinity, so integrated or purely one-sided optima do not need penalties.
constexpr double kStationarityMargin = 1e-6;  // the persistence stays below 1 - 1e-6

inline GarchParams garch_from_unconstrained(const std::vector<double>& z, const GarchSpec& spec, double scale) {
    const auto safe_exp = [](double v) { return std::exp(std::clamp(v, -50.0, 50.0)); };
    GarchParams p;
    std::size_t k = 0;
    p.mu = z[k++] * scale;
    p.omega = safe_exp(z[k++]) * scale * scale;
    const double up = safe_exp(z[k++]), slack = safe_exp(z[k++]), down = spec.gjr ? safe_exp(z[k++]) : 0.0;
    p.beta = (1.0 - kStationarityMargin) / (1.0 + up + slack + down);
    p.alpha = (spec.gjr ? 2.0 : 1.0) * up * p.beta;
    p.gamma = spec.gjr ? 2.0 * (down - up) * p.beta : 0.0;
    p.nu = spec.student_t ? 2.0 + std::exp(std::clamp(z[k++], -10.0, std::log(998.0))) : 0.0;
    return p;
}

inline std::vector<double> garch_to_unconstrained(const GarchParams& p, const GarchSpec& spec, double scale) {
    const double slack = 1.0 - kStationarityMargin - p.persistence();
    std::vector<double> z{p.mu / scale, std::log(p.omega / (scale * scale)),
                          std::log((spec.gjr ? 0.5 : 1.0) * p.alpha / p.beta), std::log(slack / p.beta)};
    if (spec.gjr) z.push_back(std::log(0.5 * (p.alpha + p.gamma) / p.beta));
    if (spec.student_t) z.push_back(std::log(p.nu - 2.0));
    return z;
}

// Chain rule: gradient in the unconstrained coordinates from the gradient `g` in (mu, omega, alpha, gamma, beta, nu).
inline void garch_unconstrained_gradient(const GarchParams& p, const double* g, const GarchSpec& spec, double scale,
                                         std::vector<double>& out) {
    const double total = 1.0 - kStationarityMargin;
    const double up = (spec.gjr ? 0.5 : 1.0) * p.alpha, down = spec.gjr ? 0.5 * (p.alpha + p.gamma) : 0.0;
    const double slack = total - up - down - p.beta;
    const double d_up = spec.gjr ? 2.0 * (g[2] - g[3]) : g[2], d_down = 2.0 * g[3], d_beta = g[4];
    const double mean = (up * d_up + down * d_down + p.beta * d_beta) / total;
    std::size_t k = 0;
    out[k++] = g[0] * scale;
    out[k++] = g[1] * p.omega;
    out[k++] = up * (d_up - mean);
    out[k++] = -slack * mean;
    if (spec.gjr) out[k++] = down * (d_down - mean);
    if (spec.student_t) out[k++] = g[5] * (p.nu - 2.0);
}

struct GarchFit {
    GarchParams params;
    double nll = 0.0;
    int evaluations = 0;
    bool converged = false;
};

// Starting values with the given persistence and total news response alpha + gamma / 2 around the sample moments.
inline GarchParams garch_start(double mean, double var, const GarchSpec& spec, double persistence, double news) {
    GarchParams p;
    p.mu = mean;
    p.alpha = spec.gjr ? 0.75 * news : news;
    p.gamma = spec.gjr ? 0.5 * news : 0.0;
    p.beta = persistence - news;
    p.omega = var * (1.0 - persistence);
    p.nu = 8.0;
    return p;
}

inline std::pair<double, double> sample_moments(const double* r, std::size_t n) {
    double mean = 0.0, var = 0.0;
    for (std::size_t t = 0; t < n; ++t) mean += r[t];
    mean /= static_cast<double>(n);
    for (std::size_t t = 0; t < n; ++t) var += (r[t] - mean) * (r[t] - mean);
    var /= static_cast<double>(n);
    if (!(var > 0.0)) throw std::invalid_argument("returns have zero variance");
    return {mean, var};
}

// Derivative-free fit with Nelder-Mead, restarted from its own solution until the likelihood stops improving. About
// ten times slower than `garch_fit`; kept as its fallback and as an independent check of the gradient.
inline GarchFit garch_fit_nelder_mead(const double* r, std::size_t n, const GarchSpec& spec) {
    const auto [mean, var] = sample_moments(r, n);
    const double scale = std::sqrt(var);
    const auto objective = [&](const std::vector<double>& z) {
        return garch_nll(r, n, garch_from_unconstrained(z, spec, scale), spec);
    };
    const std::vector<double> z = garch_to_unconstrained(garch_start(mean, var, spec, 0.96, 0.06), spec, scale);
    std::vector<double> step{0.05};
    step.resize(z.size(), 0.5);

    GarchFit fit;
    NelderMeadResult best = nelder_mead(objective, z, step, 1e-12, 1e-7, 4000);
    fit.evaluations = best.evaluations;
    for (int restart = 0; restart < 3; ++restart) {
        const NelderMeadResult again = nelder_mead(objective, best.x, step, 1e-12, 1e-7, 4000);
        fit.evaluations += again.evaluations;
        const bool improved = again.fun < best.fun - 1e-9;
        if (again.fun <= best.fun) best = again;
        if (!improved) break;
    }
    fit.params = garch_from_unconstrained(best.x, spec, scale);
    fit.nll = best.fun;
    fit.converged = best.converged;
    return fit;
}

// Maximum likelihood with BFGS and the exact gradient, from three starting points. Financial return windows can have
// several local optima (moderate persistence, near-integrated variance, or large short-lived reactions to news), and
// the starting points (persistence, news response) below cover these regimes; the best optimum is returned.
// `evaluations` counts likelihood-gradient pairs over the three runs.
inline GarchFit garch_fit(const double* r, std::size_t n, const GarchSpec& spec) {
    const auto [mean, var] = sample_moments(r, n);
    const double scale = std::sqrt(var);
    GarchWorkspace workspace;
    const auto objective = [&](const std::vector<double>& z, std::vector<double>& gradient) {
        const GarchParams p = garch_from_unconstrained(z, spec, scale);
        double g[6];
        const double nll = garch_nll_gradient(r, n, p, spec, g, workspace);
        garch_unconstrained_gradient(p, g, spec, scale, gradient);
        return nll;
    };
    const std::pair<double, double> starts[] = {{0.90, 0.05}, {0.995, 0.02}, {0.95, 0.15}};
    GarchFit fit;
    fit.nll = std::numeric_limits<double>::infinity();
    for (const auto& [persistence, news] : starts) {
        const BfgsResult run = bfgs(objective, garch_to_unconstrained(garch_start(mean, var, spec, persistence, news), spec, scale));
        fit.evaluations += run.evaluations;
        if (run.converged && run.fun < fit.nll) {
            fit.params = garch_from_unconstrained(run.x, spec, scale);
            fit.nll = run.fun;
            fit.converged = true;
        }
    }
    if (fit.converged) return fit;
    GarchFit fallback = garch_fit_nelder_mead(r, n, spec);
    fallback.evaluations += fit.evaluations;
    return fallback;
}

struct RollingGarchResult {
    std::size_t n_forecasts = 0;
    std::size_t n_alphas = 0;
    std::vector<double> mu, sigma, nu;   // one-step-ahead forecasts
    std::vector<double> fhs_var, fhs_es; // filtered historical simulation, row-major (forecast, alpha)
    std::vector<double> params;          // (fit, [mu, omega, alpha, gamma, beta, nu])
    std::vector<double> nll;
    std::vector<int> converged;
};

// Rolling one-step-ahead forecasts. Forecast i refers to observation
// window + i and uses parameters estimated on the `window` observations
// ending at the most recent refit date (refits every `refit_every` days).
// The fits are independent and run in parallel.
inline RollingGarchResult garch_rolling_forecast(const std::vector<double>& r, std::size_t window,
                                                 std::size_t refit_every, const GarchSpec& spec,
                                                 const std::vector<double>& alphas, int n_threads = 0) {
    if (window < 50 || refit_every < 1) throw std::invalid_argument("window must be >= 50 and refit_every >= 1");
    if (r.size() <= window) throw std::invalid_argument("not enough observations for the chosen window");
    for (double a : alphas)
        if (!(a > 0.0 && a < 1.0)) throw std::invalid_argument("tail probabilities must lie in (0, 1)");
    RollingGarchResult res;
    res.n_forecasts = r.size() - window;
    res.n_alphas = alphas.size();
    const std::size_t n_fits = (res.n_forecasts + refit_every - 1) / refit_every;
    std::vector<GarchFit> fits(n_fits);
    parallel_for(n_fits, n_threads, [&](std::size_t k) {
        fits[k] = garch_fit(r.data() + k * refit_every, window, spec);
    });

    res.mu.resize(res.n_forecasts);
    res.sigma.resize(res.n_forecasts);
    res.nu.resize(res.n_forecasts);
    res.fhs_var.resize(res.n_forecasts * res.n_alphas);
    res.fhs_es.resize(res.n_forecasts * res.n_alphas);
    // Order statistics needed for the most central tail probability: the rest of the sample is not sorted.
    std::size_t n_tail = 0;
    for (double a : alphas)
        n_tail = std::max(n_tail, std::min(static_cast<std::size_t>(std::floor((window - 1) * a)) + 2, window));
    parallel_for(res.n_forecasts, n_threads, [&](std::size_t i) {
        const GarchParams& p = fits[i / refit_every].params;
        const double* start = r.data() + i;
        std::vector<double> z(window);
        const double sig = std::sqrt(garch_filter(start, window, p, spec, z.data()));
        for (std::size_t j = 0; j < window; ++j) z[j] = (start[j] - p.mu) / std::sqrt(z[j]);
        std::partial_sort(z.begin(), z.begin() + static_cast<std::ptrdiff_t>(n_tail), z.end());
        res.mu[i] = p.mu;
        res.sigma[i] = sig;
        res.nu[i] = p.nu;
        for (std::size_t a = 0; a < res.n_alphas; ++a) {
            // Empirical quantile with linear interpolation (numpy's default).
            const double h = (window - 1) * alphas[a];
            const std::size_t lo = static_cast<std::size_t>(std::floor(h));
            const std::size_t hi = std::min(lo + 1, window - 1);
            const double q = z[lo] + (h - lo) * (z[hi] - z[lo]);
            double tail_sum = 0.0;
            std::size_t tail_n = 0;
            for (std::size_t j = 0; j < n_tail && z[j] <= q; ++j) {
                tail_sum += z[j];
                ++tail_n;
            }
            for (std::size_t j = n_tail; j < window; ++j) {  // not sorted, never below q: only ties count
                if (z[j] == q) {
                    tail_sum += z[j];
                    ++tail_n;
                }
            }
            res.fhs_var[i * res.n_alphas + a] = -(p.mu + sig * q);
            res.fhs_es[i * res.n_alphas + a] = -(p.mu + sig * tail_sum / tail_n);
        }
    });

    for (const GarchFit& f : fits) {
        res.params.insert(res.params.end(), {f.params.mu, f.params.omega, f.params.alpha, f.params.gamma, f.params.beta, f.params.nu});
        res.nll.push_back(f.nll);
        res.converged.push_back(f.converged ? 1 : 0);
    }
    return res;
}

// Gamma(shape, 1) variate by Marsaglia and Tsang (2000).
inline double gamma_variate(Xoshiro256& rng, double shape) {
    if (shape < 1.0) return gamma_variate(rng, shape + 1.0) * std::pow(rng.uniform(), 1.0 / shape);
    const double d = shape - 1.0 / 3.0;
    const double c = 1.0 / std::sqrt(9.0 * d);
    for (;;) {
        const double x = rng.normal();
        double v = 1.0 + c * x;
        if (v <= 0.0) continue;
        v = v * v * v;
        const double u = rng.uniform();
        if (std::log(u) < 0.5 * x * x + d - d * v + d * std::log(v)) return d * v;
    }
}

// Simulates n returns, discarding `burn` initial observations; the recursion
// starts from the unconditional variance.
inline std::vector<double> garch_simulate(const GarchParams& p, const GarchSpec& spec, std::size_t n,
                                          std::uint64_t seed, std::size_t burn = 1000) {
    const double gamma = spec.gjr ? p.gamma : 0.0;
    const double pers = p.alpha + 0.5 * gamma + p.beta;
    if (!(pers < 1.0) || !(p.omega > 0.0)) throw std::invalid_argument("parameters must be covariance stationary");
    if (spec.student_t && !(p.nu > 2.0)) throw std::invalid_argument("nu must exceed 2");
    Xoshiro256 rng(seed);
    std::vector<double> out;
    out.reserve(n);
    double s2 = p.omega / (1.0 - pers);
    for (std::size_t t = 0; t < n + burn; ++t) {
        double z = rng.normal();
        if (spec.student_t) {
            const double chi2 = 2.0 * gamma_variate(rng, 0.5 * p.nu);
            z = z / std::sqrt(chi2 / p.nu) * std::sqrt((p.nu - 2.0) / p.nu);
        }
        const double e = std::sqrt(s2) * z;
        if (t >= burn) out.push_back(p.mu + e);
        s2 = p.omega + (p.alpha + (e < 0.0 ? gamma : 0.0)) * e * e + p.beta * s2;
    }
    return out;
}

}  // namespace qe
