// Crank-Nicolson finite-difference solver for European and American options
// under Black-Scholes dynamics, written in the log-price x = ln S:
//   dV/dtau = 0.5 sigma^2 V_xx + (r - q - 0.5 sigma^2) V_x - r V,
// where tau is the time to maturity. The first steps use Rannacher smoothing
// (implicit Euler half steps) to damp the oscillations caused by the
// non-smooth payoff.
//
// American exercise is a linear complementarity problem at every time step. It is solved exactly by policy iteration
// (Howard's algorithm; Bokanowski, Maroso and Zidani, 2009; Reisinger and Witte, 2012), which alternates tridiagonal
// solves outside the exercise region with updates of that region and, started from the region of the previous step,
// ends after two or three solves. It needs no assumption on the shape of the region. Projected successive
// over-relaxation (PSOR), the classical iterative method, is kept as an independent check.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace qe {

enum class AmericanSolver { PolicyIteration, Psor };

struct FdResult {
    double price = 0.0;
    double delta = 0.0;
    double gamma = 0.0;
    std::vector<double> spot_grid;          // S values of the space grid
    std::vector<double> values;             // option values at tau = T on the grid
    std::vector<double> tau_grid;           // time to maturity after each step
    std::vector<double> exercise_boundary;  // critical spot price (American only)
    long long iterations = 0;               // policy iterations or PSOR sweeps, summed over the time steps
};

// Tridiagonal matrix with constant diagonals, factorised once (Thomas algorithm). The elimination of any block of
// consecutive rows starts in the same way, so one factorisation of size n solves every smaller block too.
class ConstantTridiagonal {
public:
    ConstantTridiagonal(double lower, double diag, double upper, std::size_t n) : lower_(lower), ratio_(n), inverse_(n) {
        double denom = diag;
        for (std::size_t i = 0; i < n; ++i) {
            if (i > 0) denom = diag - lower * ratio_[i - 1];
            inverse_[i] = 1.0 / denom;
            ratio_[i] = upper * inverse_[i];
        }
    }

    // Solves the system in place for the n unknowns that start at x.
    void solve(double* x, std::size_t n) const {
        if (n == 0) return;
        x[0] *= inverse_[0];
        for (std::size_t i = 1; i < n; ++i) x[i] = (x[i] - lower_ * x[i - 1]) * inverse_[i];
        for (std::size_t i = n - 1; i-- > 0;) x[i] -= ratio_[i] * x[i + 1];
    }

private:
    double lower_;
    std::vector<double> ratio_, inverse_;
};

// Implicit part of one time step: lo V[j-1] + di V[j] + up V[j+1] = rhs[j - 1] at the interior nodes j = 1, ..., M - 1.
struct ImplicitStep {
    double lo, di, up;
    ConstantTridiagonal factor;

    ImplicitStep(double lo_, double di_, double up_, std::size_t n) : lo(lo_), di(di_), up(up_), factor(lo_, di_, up_, n) {}
};

// Policy iteration for  min(A V - rhs, V - payoff) = 0  with the boundary values V[0] and V[M] given. `exercised` holds
// the exercise region: the starting guess on input, the solution on output. Returns the number of tridiagonal solves,
// or 0 if the region has not settled after `max_iter` updates.
inline int policy_iteration(const ImplicitStep& A, const std::vector<double>& rhs, const std::vector<double>& payoff,
                            std::vector<char>& exercised, std::vector<double>& V, double tol, int max_iter = 200) {
    const std::size_t M = V.size() - 1;
    for (int iter = 1; iter <= max_iter; ++iter) {
        for (std::size_t j = 1; j < M;) {
            if (exercised[j]) {
                V[j] = payoff[j];
                ++j;
                continue;
            }
            std::size_t end = j;
            for (; end < M && !exercised[end]; ++end) V[end] = rhs[end - 1];
            V[j] -= A.lo * (j == 1 ? V[0] : payoff[j - 1]);
            V[end - 1] -= A.up * (end == M ? V[M] : payoff[end]);
            A.factor.solve(V.data() + j, end - j);
            j = end;
        }
        bool changed = false;
        for (std::size_t j = 1; j < M; ++j) {
            const bool exercise = exercised[j] ? A.lo * V[j - 1] + A.di * V[j] + A.up * V[j + 1] - rhs[j - 1] >= -tol
                                               : V[j] < payoff[j] - tol;
            changed = changed || exercise != static_cast<bool>(exercised[j]);
            exercised[j] = exercise;
        }
        if (!changed) return iter;
    }
    return 0;
}

// Projected successive over-relaxation for the same problem, started from the current V. Returns the number of sweeps.
inline int projected_sor(const ImplicitStep& A, const std::vector<double>& rhs, const std::vector<double>& payoff,
                         std::vector<double>& V, double omega, double tol, int max_iter = 100000) {
    const std::size_t M = V.size() - 1;
    for (int iter = 1; iter <= max_iter; ++iter) {
        double max_change = 0.0;
        for (std::size_t j = 1; j < M; ++j) {
            const double gauss_seidel = (rhs[j - 1] - A.lo * V[j - 1] - A.up * V[j + 1]) / A.di;
            const double updated = std::max(payoff[j], V[j] + omega * (gauss_seidel - V[j]));
            max_change = std::max(max_change, std::abs(updated - V[j]));
            V[j] = updated;
        }
        if (max_change < tol) return iter;
    }
    return max_iter;
}

// Critical price: the edge of the exercise region that starts at the end of the grid where the option is deepest in the
// money (NaN without one). By smooth pasting the premium over the payoff leaves zero as a parabola in log S, and so does
// the discrete solution, whose second difference is constant next to the edge: the edge is therefore the vertex of the
// parabola through the last node where V equals the payoff and the next two, at most half a node away from the former.
inline double critical_price(const std::vector<double>& S, const std::vector<double>& V, const std::vector<double>& payoff,
                             bool is_call, double tol) {
    const int n = static_cast<int>(S.size()), step = is_call ? -1 : 1;
    int j = is_call ? n - 1 : 0;
    const auto exercised = [&](int i) { return payoff[i] > 0.0 && V[i] - payoff[i] < tol; };
    if (!exercised(j)) return std::numeric_limits<double>::quiet_NaN();
    while (j + step >= 0 && j + step < n && exercised(j + step)) j += step;
    if (j + 2 * step < 0 || j + 2 * step >= n || payoff[j + 2 * step] <= 0.0) return S[j];
    const double e1 = V[j + step] - payoff[j + step], e2 = V[j + 2 * step] - payoff[j + 2 * step];
    const double curvature = e2 - 2.0 * e1;
    if (curvature <= 0.0) return S[j];
    const double nodes = std::clamp((0.5 * e2 - 2.0 * e1) / curvature, -0.5, 0.5);
    return S[j] * std::pow(S[j + step] / S[j], nodes);
}

// `omega` is the relaxation parameter of PSOR and `psor_tol` its tolerance relative to the strike.
inline FdResult bs_finite_difference(double S0, double K, double T, double r, double q, double sigma,
                                     bool is_call, bool american, int n_space = 400, int n_time = 400,
                                     double n_sd = 5.0, int rannacher_steps = 2,
                                     AmericanSolver solver = AmericanSolver::PolicyIteration, double omega = 1.2,
                                     double psor_tol = 1e-12) {
    if (S0 <= 0.0 || K <= 0.0 || T <= 0.0 || sigma <= 0.0) {
        throw std::invalid_argument("S0, K, T and sigma must be positive");
    }
    if (n_space < 10 || n_time < 1) throw std::invalid_argument("grid too small");
    if (n_space % 2 != 0) ++n_space;  // keep S0 on a grid node
    const int M = n_space;
    const double x0 = std::log(S0);
    const double half_width = n_sd * sigma * std::sqrt(T) + std::abs(std::log(K / S0));
    const double dx = 2.0 * half_width / M;

    std::vector<double> S(M + 1), payoff(M + 1), V(M + 1);
    for (int j = 0; j <= M; ++j) {
        S[j] = std::exp(x0 + (j - M / 2) * dx);
        payoff[j] = is_call ? std::max(S[j] - K, 0.0) : std::max(K - S[j], 0.0);
        V[j] = payoff[j];
    }

    const double mu = r - q - 0.5 * sigma * sigma;
    const double a = 0.5 * sigma * sigma / (dx * dx) - mu / (2.0 * dx);
    const double b = -sigma * sigma / (dx * dx) - r;
    const double c = 0.5 * sigma * sigma / (dx * dx) + mu / (2.0 * dx);

    // Time-stepping schedule: Rannacher start (implicit Euler half steps), then Crank-Nicolson.
    const double dt = T / n_time;
    const int n_smooth = std::min(rannacher_steps, n_time);
    // Both have theta x step = dt / 2 and therefore the same matrix, factorised once.
    const double weight = 0.5 * dt;
    const ImplicitStep A(-weight * a, 1.0 - weight * b, -weight * c, static_cast<std::size_t>(M) - 1);

    FdResult res;
    std::vector<double> rhs(M - 1);
    std::vector<char> exercised(M + 1, 0);
    double tau = 0.0;
    for (int k = 0; k < n_time + n_smooth; ++k) {
        const bool smoothing = k < 2 * n_smooth;
        const double step = smoothing ? 0.5 * dt : dt, explicit_w = smoothing ? 0.0 : weight;
        tau += step;
        // Boundary values at the new time level.
        double left, right;
        if (is_call) {
            left = 0.0;
            right = american ? S[M] - K : S[M] * std::exp(-q * tau) - K * std::exp(-r * tau);
        } else {
            left = american ? K - S[0] : K * std::exp(-r * tau) - S[0] * std::exp(-q * tau);
            right = 0.0;
        }
        for (int j = 1; j < M; ++j) rhs[j - 1] = V[j] + explicit_w * (a * V[j - 1] + b * V[j] + c * V[j + 1]);
        V[0] = left;
        V[M] = right;
        if (!american) {
            std::copy(rhs.begin(), rhs.end(), V.begin() + 1);
            V[1] -= A.lo * left;
            V[M - 1] -= A.up * right;
            A.factor.solve(V.data() + 1, static_cast<std::size_t>(M) - 1);
        } else {
            const int solves = solver == AmericanSolver::PolicyIteration
                                   ? policy_iteration(A, rhs, payoff, exercised, V, 1e-13 * K) : 0;
            // PSOR on request, or if the exercise region did not settle.
            res.iterations += solves > 0 ? solves : projected_sor(A, rhs, payoff, V, omega, psor_tol * K);
            res.exercise_boundary.push_back(critical_price(S, V, payoff, is_call, 1e-9 * K));
            res.tau_grid.push_back(tau);
        }
    }

    const int mid = M / 2;
    const double v_x = (V[mid + 1] - V[mid - 1]) / (2.0 * dx);
    const double v_xx = (V[mid + 1] - 2.0 * V[mid] + V[mid - 1]) / (dx * dx);
    res.price = V[mid];
    res.delta = v_x / S0;
    res.gamma = (v_xx - v_x) / (S0 * S0);
    res.spot_grid = S;
    res.values = V;
    return res;
}

}  // namespace qe
