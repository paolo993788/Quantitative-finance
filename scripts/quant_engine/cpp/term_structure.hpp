// Kalman filter of the dynamic Nelson-Siegel model (Diebold, Rudebusch and Aruoba, 2006):
//   y_t = L(lambda) f_t + e_t,  e_t ~ N(0, diag(h^2)),
//   f_t - mu = A (f_{t-1} - mu) + u_t,  u_t ~ N(0, Q).
// With a diagonal measurement covariance the update uses the Woodbury identity and the matrix
// determinant lemma, so each step only needs 3 x 3 factorisations:
//   M = P^{-1} + L' H^{-1} L,  log det S = log det H + log det P + log det M,
//   v' S^{-1} v = v' H^{-1} v - b' M^{-1} b with b = L' H^{-1} v,  x+ = x + M^{-1} b,  P+ = M^{-1}.
// Missing observations (NaN) are skipped.
//
// The score of the likelihood follows from Fisher's identity: it is the expectation of the complete-data score given all
// the observations, which only needs the smoothed means and covariances of the factors (Koopman and Shephard, 1992). One
// filtering and one smoothing pass give the derivatives with respect to every parameter.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace qe {

struct DnsKalmanResult {
    double loglik = 0.0;
    std::vector<double> filtered;   // T x 3, row-major
    std::vector<double> predicted;  // T x 3, row-major
    std::vector<double> filtered_cov, predicted_cov;  // T x 9, row-major; filled for the smoother only
};

namespace detail {

// Cholesky factor of a symmetric 3 x 3 matrix (row-major); false if not positive definite.
inline bool chol3(const double* a, double* l) {
    for (int i = 0; i < 9; ++i) l[i] = 0.0;
    for (int j = 0; j < 3; ++j) {
        double s = a[j * 3 + j];
        for (int k = 0; k < j; ++k) s -= l[j * 3 + k] * l[j * 3 + k];
        if (!(s > 0.0)) return false;
        l[j * 3 + j] = std::sqrt(s);
        for (int i = j + 1; i < 3; ++i) {
            double t = a[i * 3 + j];
            for (int k = 0; k < j; ++k) t -= l[i * 3 + k] * l[j * 3 + k];
            l[i * 3 + j] = t / l[j * 3 + j];
        }
    }
    return true;
}

// Inverse of a symmetric positive definite 3 x 3 matrix from its Cholesky factor.
inline void chol3_inverse(const double* l, double* inv) {
    double li[9] = {0.0};
    for (int i = 0; i < 3; ++i) {
        li[i * 3 + i] = 1.0 / l[i * 3 + i];
        for (int j = 0; j < i; ++j) {
            double s = 0.0;
            for (int k = j; k < i; ++k) s += l[i * 3 + k] * li[k * 3 + j];
            li[i * 3 + j] = -s / l[i * 3 + i];
        }
    }
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
            double s = 0.0;
            for (int k = 0; k < 3; ++k) s += li[k * 3 + i] * li[k * 3 + j];
            inv[i * 3 + j] = s;
        }
}

inline double chol3_logdet(const double* l) {
    return 2.0 * (std::log(l[0]) + std::log(l[4]) + std::log(l[8]));
}

}  // namespace detail

// Nelson-Siegel loadings [1, (1 - e^{-x}) / x, (1 - e^{-x}) / x - e^{-x}], x = lambda * maturity (n x 3, row-major).
inline std::vector<double> ns_loadings(const std::vector<double>& maturities, double lam) {
    std::vector<double> L(maturities.size() * 3);
    for (std::size_t i = 0; i < maturities.size(); ++i) {
        const double x = lam * std::max(maturities[i], 1e-10);
        const double slope = -std::expm1(-x) / x;  // (1 - e^{-x}) / x without cancellation for small x
        L[i * 3] = 1.0;
        L[i * 3 + 1] = slope;
        L[i * 3 + 2] = slope - std::exp(-x);
    }
    return L;
}

inline DnsKalmanResult dns_kalman_filter(const std::vector<double>& Y, std::size_t T, std::size_t n,
                                         const std::vector<double>& maturities, double lam, const std::vector<double>& mu,
                                         const std::vector<double>& A, const std::vector<double>& Q,
                                         const std::vector<double>& h, const std::vector<double>& P0, bool keep_states,
                                         bool keep_covariances = false) {
    if (Y.size() != T * n || maturities.size() != n || h.size() != n || mu.size() != 3 || A.size() != 9 || Q.size() != 9 ||
        P0.size() != 9)
        throw std::invalid_argument("inconsistent dimensions in dns_kalman_filter");
    const double log2pi = std::log(2.0 * 3.14159265358979323846);
    const std::vector<double> L = ns_loadings(maturities, lam);
    std::vector<double> inv_h2(n), log_h2(n);
    for (std::size_t i = 0; i < n; ++i) {
        if (!(h[i] > 0.0)) throw std::invalid_argument("measurement standard deviations must be positive");
        inv_h2[i] = 1.0 / (h[i] * h[i]);
        log_h2[i] = 2.0 * std::log(h[i]);
    }
    DnsKalmanResult res;
    if (keep_states) {
        res.filtered.assign(T * 3, 0.0);
        res.predicted.assign(T * 3, 0.0);
    }
    if (keep_covariances) {
        res.filtered_cov.assign(T * 9, 0.0);
        res.predicted_cov.assign(T * 9, 0.0);
    }
    double x[3] = {mu[0], mu[1], mu[2]};
    double P[9];
    for (int i = 0; i < 9; ++i) P[i] = P0[i];
    double lp[9], pinv[9], M[9], lm[9], minv[9];
    for (std::size_t t = 0; t < T; ++t) {
        if (t > 0) {
            double d[3], xn[3], AP[9], Pn[9];
            for (int i = 0; i < 3; ++i) d[i] = x[i] - mu[i];
            for (int i = 0; i < 3; ++i) xn[i] = mu[i] + A[i * 3] * d[0] + A[i * 3 + 1] * d[1] + A[i * 3 + 2] * d[2];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) AP[i * 3 + j] = A[i * 3] * P[j] + A[i * 3 + 1] * P[3 + j] + A[i * 3 + 2] * P[6 + j];
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    Pn[i * 3 + j] = AP[i * 3] * A[j * 3] + AP[i * 3 + 1] * A[j * 3 + 1] + AP[i * 3 + 2] * A[j * 3 + 2] + Q[i * 3 + j];
            for (int i = 0; i < 3; ++i) x[i] = xn[i];
            for (int i = 0; i < 9; ++i) P[i] = Pn[i];
        }
        if (keep_states)
            for (int i = 0; i < 3; ++i) res.predicted[t * 3 + i] = x[i];
        if (keep_covariances) std::copy(P, P + 9, res.predicted_cov.begin() + static_cast<std::ptrdiff_t>(t * 9));
        double b[3] = {0.0, 0.0, 0.0}, G[9] = {0.0};
        double quad = 0.0, logdet_h = 0.0;
        std::size_t m = 0;
        for (std::size_t i = 0; i < n; ++i) {
            const double y = Y[t * n + i];
            if (!std::isfinite(y)) continue;
            const double* li = &L[i * 3];
            const double v = y - (li[0] * x[0] + li[1] * x[1] + li[2] * x[2]);
            quad += v * v * inv_h2[i];
            logdet_h += log_h2[i];
            for (int a = 0; a < 3; ++a) {
                b[a] += li[a] * inv_h2[i] * v;
                for (int c = 0; c < 3; ++c) G[a * 3 + c] += li[a] * inv_h2[i] * li[c];
            }
            ++m;
        }
        if (m > 0) {
            if (!detail::chol3(P, lp)) {
                res.loglik = -std::numeric_limits<double>::infinity();
                return res;
            }
            detail::chol3_inverse(lp, pinv);
            for (int i = 0; i < 9; ++i) M[i] = pinv[i] + G[i];
            if (!detail::chol3(M, lm)) {
                res.loglik = -std::numeric_limits<double>::infinity();
                return res;
            }
            detail::chol3_inverse(lm, minv);
            double mb[3];
            for (int i = 0; i < 3; ++i) mb[i] = minv[i * 3] * b[0] + minv[i * 3 + 1] * b[1] + minv[i * 3 + 2] * b[2];
            const double quad_s = quad - (b[0] * mb[0] + b[1] * mb[1] + b[2] * mb[2]);
            res.loglik -= 0.5 * (static_cast<double>(m) * log2pi + logdet_h + detail::chol3_logdet(lp) +
                                 detail::chol3_logdet(lm) + quad_s);
            for (int i = 0; i < 3; ++i) x[i] += mb[i];
            for (int i = 0; i < 9; ++i) P[i] = minv[i];
        }
        if (keep_states)
            for (int i = 0; i < 3; ++i) res.filtered[t * 3 + i] = x[i];
        if (keep_covariances) std::copy(P, P + 9, res.filtered_cov.begin() + static_cast<std::ptrdiff_t>(t * 9));
    }
    return res;
}

// Derivatives of the log-likelihood with respect to the parameters of the state space. Those with respect to the
// symmetric matrices Q and P0 are symmetric matrices G such that dl = sum_ij G_ij dQ_ij. P0 is treated as a separate
// parameter: when it is a function of A and Q the caller applies the chain rule.
struct DnsScore {
    double loglik = 0.0;
    double lam = 0.0;
    std::array<double, 3> mu{};
    std::array<double, 9> A{}, Q{}, P0{};
    std::vector<double> log_h;
};

namespace detail {

using Mat3 = std::array<double, 9>;
using Vec3 = std::array<double, 3>;

inline Mat3 mat3(const double* a) {
    Mat3 out;
    std::copy(a, a + 9, out.begin());
    return out;
}
inline Mat3 operator*(const Mat3& a, const Mat3& b) {
    Mat3 c{};
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t k = 0; k < 3; ++k)
            for (std::size_t j = 0; j < 3; ++j) c[i * 3 + j] += a[i * 3 + k] * b[k * 3 + j];
    return c;
}
inline Vec3 operator*(const Mat3& a, const Vec3& v) {
    Vec3 out{};
    for (std::size_t i = 0; i < 3; ++i) out[i] = a[i * 3] * v[0] + a[i * 3 + 1] * v[1] + a[i * 3 + 2] * v[2];
    return out;
}
inline Mat3 add(const Mat3& a, const Mat3& b, double weight = 1.0) {  // a + weight b
    Mat3 c;
    for (std::size_t i = 0; i < 9; ++i) c[i] = a[i] + weight * b[i];
    return c;
}
inline Mat3 transpose(const Mat3& a) { return {a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]}; }
inline Mat3 outer(const Vec3& a, const Vec3& b) {
    Mat3 c;
    for (std::size_t i = 0; i < 3; ++i)
        for (std::size_t j = 0; j < 3; ++j) c[i * 3 + j] = a[i] * b[j];
    return c;
}
inline Mat3 inverse_spd(const Mat3& a) {
    double l[9];
    Mat3 inv;
    if (!chol3(a.data(), l)) throw std::invalid_argument("covariance matrix is not positive definite");
    chol3_inverse(l, inv.data());
    return inv;
}

}  // namespace detail

inline DnsScore dns_score(const std::vector<double>& Y, std::size_t T, std::size_t n, const std::vector<double>& maturities,
                          double lam, const std::vector<double>& mu, const std::vector<double>& A,
                          const std::vector<double>& Q, const std::vector<double>& h, const std::vector<double>& P0) {
    using namespace detail;
    const DnsKalmanResult kf = dns_kalman_filter(Y, T, n, maturities, lam, mu, A, Q, h, P0, true, true);
    DnsScore score;
    score.loglik = kf.loglik;
    score.log_h.assign(n, 0.0);
    if (!std::isfinite(kf.loglik)) return score;

    const std::vector<double> L = ns_loadings(maturities, lam);
    std::vector<double> dL(n * 3, 0.0);  // derivative of the loadings with respect to lambda
    for (std::size_t i = 0; i < n; ++i) {
        const double x = lam * std::max(maturities[i], 1e-10), decay = std::exp(-x);
        dL[i * 3 + 1] = maturities[i] * (decay - L[i * 3 + 1]) / x;
        dL[i * 3 + 2] = dL[i * 3 + 1] + maturities[i] * decay;
    }
    const Mat3 a = mat3(A.data()), a_t = transpose(a), q = mat3(Q.data()), q_inv = inverse_spd(q), p0 = mat3(P0.data());
    const auto vec = [](const std::vector<double>& v, std::size_t t) { return Vec3{v[t * 3], v[t * 3 + 1], v[t * 3 + 2]}; };
    const auto deviation = [&](const Vec3& f) { return Vec3{f[0] - mu[0], f[1] - mu[1], f[2] - mu[2]}; };

    Vec3 f = vec(kf.filtered, T - 1);  // smoothed mean and covariance at date t
    Mat3 P = mat3(&kf.filtered_cov[(T - 1) * 9]);
    Mat3 sum_uu{}, sum_ud{};           // sums of E[u_t u_t'] and E[u_t (f_{t-1} - mu)']
    Vec3 sum_u{};
    for (std::size_t t = T; t-- > 0;) {
        for (std::size_t i = 0; i < n; ++i) {
            const double y = Y[t * n + i];
            if (!std::isfinite(y)) continue;
            const Vec3 l{L[i * 3], L[i * 3 + 1], L[i * 3 + 2]}, dl{0.0, dL[i * 3 + 1], dL[i * 3 + 2]};
            const Vec3 Pl = P * l;
            const double e = y - (l[0] * f[0] + l[1] * f[1] + l[2] * f[2]), inv_h2 = 1.0 / (h[i] * h[i]);
            score.log_h[i] += (e * e + l[0] * Pl[0] + l[1] * Pl[1] + l[2] * Pl[2]) * inv_h2 - 1.0;
            score.lam += (e * (dl[1] * f[1] + dl[2] * f[2]) - (dl[1] * Pl[1] + dl[2] * Pl[2])) * inv_h2;
        }
        const Vec3 d = deviation(f);
        if (t == 0) {
            const Mat3 p0_inv = inverse_spd(p0);
            const Mat3 g = p0_inv * add(add(P, outer(d, d)), p0, -1.0) * p0_inv;
            const Vec3 initial = p0_inv * d;
            for (std::size_t i = 0; i < 9; ++i) score.P0[i] = 0.5 * g[i];
            for (std::size_t i = 0; i < 3; ++i) score.mu[i] += initial[i];
            break;
        }
        // Smoothed moments at t - 1 and covariance between the two dates (Rauch, Tung and Striebel, 1965).
        const Mat3 filtered = mat3(&kf.filtered_cov[(t - 1) * 9]), predicted = mat3(&kf.predicted_cov[t * 9]);
        const Mat3 J = filtered * a_t * inverse_spd(predicted), J_t = transpose(J);
        const Vec3 x_pred = vec(kf.predicted, t), x_filt = vec(kf.filtered, t - 1);
        const Vec3 step = J * Vec3{f[0] - x_pred[0], f[1] - x_pred[1], f[2] - x_pred[2]};
        const Vec3 f_prev{x_filt[0] + step[0], x_filt[1] + step[1], x_filt[2] + step[2]};
        const Mat3 P_prev = add(filtered, J * add(P, predicted, -1.0) * J_t);
        const Vec3 d_prev = deviation(f_prev), a_d = a * d_prev;
        const Mat3 s_tt = add(P, outer(d, d)), s_tp = add(P * J_t, outer(d, d_prev)), s_pp = add(P_prev, outer(d_prev, d_prev));
        const Mat3 cross = s_tp * a_t;
        sum_uu = add(sum_uu, add(add(add(s_tt, cross, -1.0), transpose(cross), -1.0), a * s_pp * a_t));
        sum_ud = add(sum_ud, add(s_tp, a * s_pp, -1.0));
        for (std::size_t i = 0; i < 3; ++i) sum_u[i] += d[i] - a_d[i];
        f = f_prev;
        P = P_prev;
    }
    score.A = q_inv * sum_ud;
    const Mat3 g_q = q_inv * add(sum_uu, q, -static_cast<double>(T - 1)) * q_inv;
    for (std::size_t i = 0; i < 9; ++i) score.Q[i] = 0.5 * g_q[i];
    const Vec3 w = q_inv * sum_u, a_w = a_t * w;
    for (std::size_t i = 0; i < 3; ++i) score.mu[i] += w[i] - a_w[i];
    return score;
}

}  // namespace qe
