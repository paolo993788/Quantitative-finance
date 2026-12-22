// Heston (1993) stochastic volatility model:
//   dS_t = (r - q) S_t dt + sqrt(v_t) S_t dW_t^S
//   dv_t = kappa (theta - v_t) dt + sigma sqrt(v_t) dW_t^v,   d<W^S, W^v>_t = rho dt
//
// European prices come from Lewis' (2001) single Fourier integral with a Black-Scholes control variate (Andersen and
// Piterbarg, 2010, section 9.3) and the characteristic function in the "little Heston trap" form (Albrecher, Mayer,
// Schoutens and Tistaert, 2007), which has no branch-cut discontinuity. Options with the same maturity share the
// evaluations of the characteristic function, and its closed-form derivatives give the gradient of the prices with
// respect to the five parameters (as in Cui, del Bano Rollin and Germano, 2017) for the calibration.
//
// Monte Carlo prices use the Quadratic-Exponential (QE) scheme of Andersen (2008) for the variance and his central
// discretisation of log S.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <utility>
#include <vector>

#include "black_scholes.hpp"
#include "parallel.hpp"
#include "random.hpp"

namespace qe {

struct HestonParams {
    double v0;     // initial variance
    double kappa;  // mean-reversion speed
    double theta;  // long-run variance
    double sigma;  // volatility of variance
    double rho;    // correlation between the two Brownian motions

    void validate() const {
        if (!(v0 >= 0.0) || !(kappa > 0.0) || !(theta > 0.0) || !(sigma > 0.0) || !(rho >= -1.0 && rho <= 1.0)) {
            throw std::invalid_argument("invalid Heston parameters: need v0>=0, kappa>0, theta>0, sigma>0, |rho|<=1");
        }
    }
};

// Characteristic function of X_T = ln(S_T / S_0): E[exp(i u X_T)].
inline std::complex<double> heston_cf(std::complex<double> u, double T, double r, double q,
                                      const HestonParams& p) {
    using cd = std::complex<double>;
    const cd i(0.0, 1.0);
    const cd iu = i * u;
    const double s2 = p.sigma * p.sigma;
    const cd a = p.kappa - p.rho * p.sigma * iu;
    const cd d = std::sqrt(a * a + s2 * (iu + u * u));
    const cd g = (a - d) / (a + d);
    const cd e = std::exp(-d * T);
    const cd C = (r - q) * iu * T +
                 (p.kappa * p.theta / s2) * ((a - d) * T - 2.0 * std::log((1.0 - g * e) / (1.0 - g)));
    const cd D = ((a - d) / s2) * (1.0 - e) / (1.0 - g * e);
    return std::exp(C + D * p.v0);
}

// Gauss-Legendre nodes and weights on [-1, 1], computed by Newton iteration.
struct GaussLegendre {
    std::vector<double> nodes;
    std::vector<double> weights;
};

inline GaussLegendre make_gauss_legendre(int n) {
    GaussLegendre gl;
    gl.nodes.assign(n, 0.0);
    gl.weights.assign(n, 0.0);
    for (int i = 0; i < (n + 1) / 2; ++i) {
        double z = std::cos(kPi * (i + 0.75) / (n + 0.5));
        double pp = 0.0;
        for (int iter = 0; iter < 100; ++iter) {
            double p1 = 1.0, p2 = 0.0;
            for (int j = 1; j <= n; ++j) {
                const double p3 = p2;
                p2 = p1;
                p1 = ((2.0 * j - 1.0) * z * p2 - (j - 1.0) * p3) / j;
            }
            pp = n * (z * p1 - p2) / (z * z - 1.0);
            const double z_old = z;
            z = z_old - p1 / pp;
            if (std::abs(z - z_old) < 1e-15) break;
        }
        gl.nodes[i] = -z;
        gl.nodes[n - 1 - i] = z;
        gl.weights[i] = gl.weights[n - 1 - i] = 2.0 / ((1.0 - z * z) * pp * pp);
    }
    return gl;
}

inline const GaussLegendre& gauss_legendre_16() {
    static const GaussLegendre gl = make_gauss_legendre(16);
    return gl;
}

inline std::complex<double> reciprocal(std::complex<double> z) { return std::conj(z) / std::norm(z); }

// ln(1 + z) without cancellation for small |z|.
inline std::complex<double> complex_log1p(std::complex<double> z) {
    return {0.5 * std::log1p(2.0 * z.real() + std::norm(z)), std::atan2(z.imag(), 1.0 + z.real())};
}

// psi(u) = E[exp(i (u - i/2) Y)] with Y = ln(S_T / F) and F the forward, for real u, and optionally its derivatives
// with respect to (v0, kappa, theta, sigma, rho). With m = u^2 + 1/4 and
//   a = kappa - rho sigma (1/2 + i u),   d = sqrt(a^2 + sigma^2 m),   e = exp(-d T),   P = a (1 - e) + d (1 + e),
// the transform is exp(kappa theta L + v0 D), where
//   D = -m (1 - e) / P,   L = [(a - d) T - 2 ln(P / (2 d))] / sigma^2.
// Both are evaluated through (a - d) / sigma^2 = -m / (a + d), which stays accurate when sigma tends to zero.
inline std::complex<double> heston_transform(double u, double T, const HestonParams& p,
                                             std::complex<double>* gradient = nullptr) {
    using cd = std::complex<double>;
    const double s = p.sigma, s2 = s * s, m = u * u + 0.25;
    const cd iu(0.5, u);  // i (u - i/2)
    const cd a = p.kappa - p.rho * s * iu;
    const cd d = std::sqrt(a * a + s2 * m);
    const cd e = std::exp(-d * T), one_minus_e = 1.0 - e;
    const bool aligned = a.real() * d.real() + a.imag() * d.imag() >= 0.0;  // no cancellation in a + d
    const cd c = aligned ? -m * reciprocal(a + d) : (a - d) / s2;            // (a - d) / sigma^2
    const cd inv_d = reciprocal(d);
    const cd w = 0.5 * s2 * c * one_minus_e * inv_d;                         // P / (2 d) - 1
    const cd inv_P = 0.5 * inv_d * reciprocal(1.0 + w);
    const cd D = -m * one_minus_e * inv_P;
    const cd L = c * T - (2.0 / s2) * complex_log1p(w);
    const double kt = p.kappa * p.theta;
    const cd psi = std::exp(kt * L + p.v0 * D);
    if (gradient) {
        // Chain rule through a and d for x = kappa, sigma, rho.
        const cd a_x[3] = {1.0, -p.rho * iu, -s * iu};
        const cd d_x[3] = {a * inv_d, (a * a_x[1] + s * m) * inv_d, a * a_x[2] * inv_d};
        cd D_x[3], L_x[3];
        for (int x = 0; x < 3; ++x) {
            const cd e_x = -T * d_x[x] * e;
            const cd P_x = a_x[x] * one_minus_e + d_x[x] * (1.0 + e) + (d - a) * e_x;
            D_x[x] = (m * e_x - D * P_x) * inv_P;
            L_x[x] = ((a_x[x] - d_x[x]) * T - 2.0 * (P_x * inv_P - d_x[x] * inv_d)) / s2;
        }
        L_x[1] -= 2.0 / s * L;
        gradient[0] = psi * D;
        gradient[1] = psi * (p.theta * L + kt * L_x[0] + p.v0 * D_x[0]);
        gradient[2] = psi * p.kappa * L;
        gradient[3] = psi * (kt * L_x[1] + p.v0 * D_x[1]);
        gradient[4] = psi * (kt * L_x[2] + p.v0 * D_x[2]);
    }
    return psi;
}

// Prices of European options with the same maturity and rates, for n strikes, and optionally their derivatives with
// respect to (v0, kappa, theta, sigma, rho), row-major n x 5:
//   C = C_BS(w) - sqrt(S K) e^{-(r + q) T / 2} / pi  Int_0^inf Re[ e^{i u x} (psi(u) - psi_BS(u)) ] / (u^2 + 1/4) du,
// with x = ln(F / K) and psi_BS(u) = exp(-w (u^2 + 1/4) / 2) the Black-Scholes transform for the total variance w.
// The control variate removes the poles of the integrand at u = +-i/2 and most of its size; w is the expected
// integrated variance. The integral uses 16-point Gauss-Legendre panels on nodes that do not depend on the strikes
// and stops when the bound on its tail is below 1e-14, whatever the strike.
inline void heston_strip(double S, const double* K, std::size_t n, double T, double r, double q, const HestonParams& p,
                         bool is_call, double* price, double* gradient = nullptr) {
    using cd = std::complex<double>;
    if (!(S > 0.0) || !(T > 0.0)) throw std::invalid_argument("S, K and T must be positive");
    const GaussLegendre& gl = gauss_legendre_16();
    const std::size_t nodes = gl.nodes.size(), n_out = gradient ? 6 : 1;
    const double w = p.theta * T - (p.v0 - p.theta) * std::expm1(-p.kappa * T) / p.kappa;
    // The integrand varies on the scale of the standard deviation of ln S_T and, for a high volatility of variance,
    // on the distance of its closest singularities (the critical moments), of order 1 / (sigma T).
    const double h = 1.0 / std::max(std::sqrt(w), 0.2 * p.sigma * T);

    std::vector<double> x(n), integral(n * n_out, 0.0);
    std::vector<cd> rotation(n * nodes);  // exp(i x (node offset within a panel))
    for (std::size_t k = 0; k < n; ++k) {
        if (!(K[k] > 0.0)) throw std::invalid_argument("S, K and T must be positive");
        x[k] = std::log(S / K[k]) + (r - q) * T;
        for (std::size_t j = 0; j < nodes; ++j) rotation[k * nodes + j] = std::polar(1.0, 0.5 * h * (gl.nodes[j] + 1.0) * x[k]);
    }
    std::vector<cd> f(nodes * n_out);
    for (int panel = 0; panel < 100000; ++panel) {
        const double start = panel * h;
        double size = 0.0, gradient_size = 0.0;
        for (std::size_t j = 0; j < nodes; ++j) {
            const double u = start + 0.5 * h * (gl.nodes[j] + 1.0), m = u * u + 0.25;
            const double weight = 0.5 * h * gl.weights[j] / m;
            cd g[5];
            f[j] = weight * (heston_transform(u, T, p, gradient ? g : nullptr) - std::exp(-0.5 * w * m));
            size += std::abs(f[j]);
            for (std::size_t o = 1; o < n_out; ++o) {
                f[o * nodes + j] = weight * g[o - 1];
                gradient_size = std::max(gradient_size, std::abs(f[o * nodes + j]));
            }
        }
        for (std::size_t k = 0; k < n; ++k) {
            const cd turn = std::polar(1.0, start * x[k]);
            for (std::size_t o = 0; o < n_out; ++o) {
                double re = 0.0, im = 0.0;  // sum of f times the rotation within the panel
                const cd* fo = f.data() + o * nodes;
                const cd* rot = rotation.data() + k * nodes;
                for (std::size_t j = 0; j < nodes; ++j) {
                    re += fo[j].real() * rot[j].real() - fo[j].imag() * rot[j].imag();
                    im += fo[j].real() * rot[j].imag() + fo[j].imag() * rot[j].real();
                }
                integral[k * n_out + o] += turn.real() * re - turn.imag() * im;
            }
        }
        // |psi| decreases, so the tail of an integrand of order 1 / u^2 is at most (panels so far) x (last panel).
        if (size * (panel + 1.0) < 1e-14 && gradient_size * (panel + 1.0) < 1e-12) break;
    }
    const double df_r = std::exp(-r * T), df_q = std::exp(-q * T), vol = std::sqrt(w / T);
    for (std::size_t k = 0; k < n; ++k) {
        const double scale = std::sqrt(S * df_q * K[k] * df_r) / kPi;
        price[k] = bs_price(S, K[k], T, r, q, vol, is_call) - scale * integral[k * n_out];  // same for calls and puts
        for (std::size_t o = 1; o < n_out; ++o) gradient[k * 5 + o - 1] = -scale * integral[k * n_out + o];
    }
}

struct HestonPrices {
    std::vector<double> price;
    std::vector<double> gradient;  // row-major n x 5, derivatives with respect to (v0, kappa, theta, sigma, rho)
};

// Option surface: the options are grouped by maturity and rate, and each group is priced with one integration.
inline HestonPrices heston_prices(double S, const std::vector<double>& K, const std::vector<double>& T,
                                  const std::vector<double>& r, double q, const HestonParams& p, bool is_call,
                                  bool with_gradient = false) {
    p.validate();
    if (T.size() != K.size() || r.size() != K.size())
        throw std::invalid_argument("strikes, maturities and rates must have the same length");
    std::map<std::pair<double, double>, std::vector<std::size_t>> groups;
    for (std::size_t i = 0; i < K.size(); ++i) groups[{T[i], r[i]}].push_back(i);
    HestonPrices out;
    out.price.resize(K.size());
    if (with_gradient) out.gradient.resize(5 * K.size());
    std::vector<double> strikes, price, gradient;
    for (const auto& [key, members] : groups) {
        strikes.clear();
        for (std::size_t i : members) strikes.push_back(K[i]);
        price.resize(members.size());
        gradient.resize(with_gradient ? 5 * members.size() : 0);
        heston_strip(S, strikes.data(), strikes.size(), key.first, key.second, q, p, is_call, price.data(),
                     with_gradient ? gradient.data() : nullptr);
        for (std::size_t k = 0; k < members.size(); ++k) {
            out.price[members[k]] = price[k];
            if (with_gradient) std::copy_n(gradient.begin() + static_cast<std::ptrdiff_t>(5 * k), 5,
                                           out.gradient.begin() + static_cast<std::ptrdiff_t>(5 * members[k]));
        }
    }
    return out;
}

inline double heston_price(double S, double K, double T, double r, double q, const HestonParams& p, bool is_call) {
    p.validate();
    double price = 0.0;
    heston_strip(S, &K, 1, T, r, q, p, is_call, &price);
    return price;
}

// One step of the QE scheme (critical switching value psi_c = 1.5, central discretisation gamma_1 = gamma_2 = 1/2).
class HestonQeStep {
public:
    HestonQeStep(const HestonParams& p, double dt)
        : theta_(p.theta), decay_(std::exp(-p.kappa * dt)),
          var_v_(p.sigma * p.sigma * decay_ * (1.0 - decay_) / p.kappa),
          var_0_(p.theta * p.sigma * p.sigma * (1.0 - decay_) * (1.0 - decay_) / (2.0 * p.kappa)),
          k0_(-p.rho * p.kappa * p.theta * dt / p.sigma),
          k1_(0.5 * dt * (p.kappa * p.rho / p.sigma - 0.5) - p.rho / p.sigma),
          k2_(0.5 * dt * (p.kappa * p.rho / p.sigma - 0.5) + p.rho / p.sigma),
          k3_(0.5 * dt * (1.0 - p.rho * p.rho)) {}

    // Advances the variance v and returns the change of ln S net of its drift.
    double operator()(double& v, Xoshiro256& rng) const {
        const double m = theta_ + (v - theta_) * decay_;
        const double psi = (v * var_v_ + var_0_) / (m * m);
        double v_next;
        if (psi <= 1.5) {
            const double inv = 2.0 / psi;
            const double b2 = inv - 1.0 + std::sqrt(inv * (inv - 1.0));
            const double z = std::sqrt(b2) + rng.normal();
            v_next = m / (1.0 + b2) * z * z;
        } else {
            const double prob = (psi - 1.0) / (psi + 1.0);
            const double u = rng.uniform();
            v_next = u <= prob ? 0.0 : std::log((1.0 - prob) / (1.0 - u)) * m / (1.0 - prob);
        }
        const double x = k0_ + k1_ * v + k2_ * v_next + std::sqrt(std::max(k3_ * (v + v_next), 0.0)) * rng.normal();
        v = v_next;
        return x;
    }

private:
    double theta_, decay_, var_v_, var_0_, k0_, k1_, k2_, k3_;
};

struct HestonMcResult {
    std::vector<double> call;
    std::vector<double> call_se;
    std::vector<double> put;
    std::vector<double> put_se;
    double forward = 0.0;     // Monte Carlo estimate of E[S_T]
    double forward_se = 0.0;  // its standard error
};

// Monte Carlo prices of European calls and puts for several strikes with the QE scheme. Paths are simulated in blocks
// of 4096, each with its own random stream, so results are reproducible for a given seed whatever the number of
// threads.
inline HestonMcResult heston_mc_qe(double S0, const std::vector<double>& strikes, double T, double r,
                                   double q, const HestonParams& p, int n_steps, long long n_paths,
                                   std::uint64_t seed, int n_threads = 0) {
    p.validate();
    if (n_steps < 1 || n_paths < 2 || T <= 0.0 || S0 <= 0.0) {
        throw std::invalid_argument("need n_steps >= 1, n_paths >= 2, T > 0 and S0 > 0");
    }
    const std::size_t n_strikes = strikes.size();
    const double dt = T / n_steps;
    const HestonQeStep advance(p, dt);
    const double drift = (r - q) * dt;
    const double lnS0 = std::log(S0);

    const long long block = 4096;
    const std::size_t n_blocks = static_cast<std::size_t>((n_paths + block - 1) / block);
    const std::size_t stride = 4 * n_strikes + 2;
    std::vector<double> acc(n_blocks * stride, 0.0);

    parallel_for(n_blocks, n_threads, [&](std::size_t b) {
        Xoshiro256 rng(seed, b);
        double* out = acc.data() + b * stride;
        const long long start = static_cast<long long>(b) * block;
        const long long stop = std::min(n_paths, start + block);
        for (long long path = start; path < stop; ++path) {
            double lnS = lnS0;
            double v = p.v0;
            for (int step = 0; step < n_steps; ++step) lnS += drift + advance(v, rng);
            const double ST = std::exp(lnS);
            for (std::size_t j = 0; j < n_strikes; ++j) {
                const double c = std::max(ST - strikes[j], 0.0);
                const double pu = std::max(strikes[j] - ST, 0.0);
                out[4 * j] += c;
                out[4 * j + 1] += c * c;
                out[4 * j + 2] += pu;
                out[4 * j + 3] += pu * pu;
            }
            out[4 * n_strikes] += ST;
            out[4 * n_strikes + 1] += ST * ST;
        }
    });

    // Combine block sums in a fixed order for bitwise reproducibility.
    std::vector<double> total(stride, 0.0);
    for (std::size_t b = 0; b < n_blocks; ++b)
        for (std::size_t j = 0; j < stride; ++j) total[j] += acc[b * stride + j];

    const double n = static_cast<double>(n_paths);
    const double df = std::exp(-r * T);
    auto mean_se = [n](double sum, double sum_sq, double& mean, double& se) {
        mean = sum / n;
        const double var = std::max(sum_sq / n - mean * mean, 0.0) * n / (n - 1.0);
        se = std::sqrt(var / n);
    };
    HestonMcResult res;
    res.call.resize(n_strikes);
    res.call_se.resize(n_strikes);
    res.put.resize(n_strikes);
    res.put_se.resize(n_strikes);
    for (std::size_t j = 0; j < n_strikes; ++j) {
        double mean, se;
        mean_se(total[4 * j], total[4 * j + 1], mean, se);
        res.call[j] = df * mean;
        res.call_se[j] = df * se;
        mean_se(total[4 * j + 2], total[4 * j + 3], mean, se);
        res.put[j] = df * mean;
        res.put_se[j] = df * se;
    }
    mean_se(total[4 * n_strikes], total[4 * n_strikes + 1], res.forward, res.forward_se);
    return res;
}

}  // namespace qe
