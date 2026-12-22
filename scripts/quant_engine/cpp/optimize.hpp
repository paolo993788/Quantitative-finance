// Unconstrained minimisers used by the C++ estimators, so that the many independent fits of a rolling backtest never
// call back into Python:
// * `bfgs`: quasi-Newton BFGS for smooth objectives with an analytic gradient (Nocedal and Wright, 2006, chapter 6);
// * `nelder_mead`: derivative-free simplex method (Nelder and Mead, 1965) with the standard coefficients discussed by
//   Lagarias, Reeds, Wright and Wright (1998), the fallback and the independent check of the gradient-based fits.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>
#include <vector>

namespace qe {

struct BfgsResult {
    std::vector<double> x;
    double fun = 0.0;
    double decrease = 0.0;  // decrease still expected by the quadratic model, g' H g / 2, at x
    int iterations = 0;
    int evaluations = 0;    // joint evaluations of the function and its gradient
    bool converged = false;
};

// Minimises f, called as `double f(const std::vector<double>& x, std::vector<double>& gradient)`, from x0.
//
// The step satisfies the weak Wolfe conditions (c1 = 1e-4, c2 = 0.9), found by the bracketing search of Lewis and
// Overton (2013), so the approximation H of the inverse Hessian stays positive definite. Points where f is not finite
// are rejected by the search. The iteration stops when the quadratic model expects to lower f by less than `ftol`:
// for a negative log-likelihood, a distance of sqrt(2 ftol) standard errors from the optimum.
template <class Objective>
BfgsResult bfgs(Objective&& f, std::vector<double> x0, double ftol = 1e-12, int max_iter = 500) {
    const std::size_t n = x0.size();
    const double c1 = 1e-4, c2 = 0.9;
    BfgsResult res;
    res.x = std::move(x0);
    std::vector<double> g(n), H(n * n, 0.0), d(n), trial(n), g_trial(n), s(n), y(n), Hy(n);
    const auto dot = [n](const std::vector<double>& a, const std::vector<double>& b) {
        double sum = 0.0;
        for (std::size_t i = 0; i < n; ++i) sum += a[i] * b[i];
        return sum;
    };
    const auto reset = [&] {
        std::fill(H.begin(), H.end(), 0.0);
        for (std::size_t i = 0; i < n; ++i) H[i * n + i] = 1.0;
    };
    reset();
    bool scaled = false;  // H scaled with the first curvature pair
    double fun = f(res.x, g);
    ++res.evaluations;
    for (res.iterations = 0; res.iterations < max_iter; ++res.iterations) {
        for (std::size_t i = 0; i < n; ++i) {
            d[i] = 0.0;
            for (std::size_t j = 0; j < n; ++j) d[i] -= H[i * n + j] * g[j];
        }
        double slope = dot(g, d);
        res.decrease = -0.5 * slope;
        if (!std::isfinite(slope)) break;
        if (scaled && res.decrease < ftol) {
            res.converged = true;
            break;
        }
        // The first step has no curvature information: limit its length to one.
        double t = scaled ? 1.0 : std::min(1.0, 1.0 / std::sqrt(std::max(-slope, std::numeric_limits<double>::min())));
        double lower = 0.0, upper = std::numeric_limits<double>::infinity(), f_trial = fun;
        bool accepted = false;
        for (int k = 0; k < 60; ++k) {
            for (std::size_t i = 0; i < n; ++i) trial[i] = res.x[i] + t * d[i];
            f_trial = f(trial, g_trial);
            ++res.evaluations;
            const double slope_trial = dot(g_trial, d);
            // Close to the optimum the decrease falls below the rounding error of f: there the slopes decide (the
            // approximate Wolfe conditions of Hager and Zhang, 2005).
            const bool lower_value = f_trial <= fun + c1 * t * slope ||
                                     (f_trial <= fun + 1e-13 * (1.0 + std::abs(fun)) && slope_trial <= (2.0 * c1 - 1.0) * slope);
            if (!lower_value) upper = t;
            else if (slope_trial < c2 * slope) lower = t;
            else {
                accepted = true;
                break;
            }
            t = std::isfinite(upper) ? 0.5 * (lower + upper) : 2.0 * t;
        }
        if (!accepted) {
            // The objective no longer resolves the decrease: at the optimum up to rounding when little is expected,
            // otherwise start again once from steepest descent.
            if (res.decrease < 1e-8 * (1.0 + std::abs(fun)) || !scaled) {
                res.converged = scaled && res.decrease < 1e-8 * (1.0 + std::abs(fun));
                break;
            }
            reset();
            scaled = false;
            continue;
        }
        for (std::size_t i = 0; i < n; ++i) {
            s[i] = trial[i] - res.x[i];
            y[i] = g_trial[i] - g[i];
        }
        const double sy = dot(s, y);
        if (sy > 0.0) {
            if (!scaled) {
                const double scale = sy / dot(y, y);
                for (std::size_t i = 0; i < n; ++i) H[i * n + i] = scale;
                scaled = true;
            }
            for (std::size_t i = 0; i < n; ++i) {
                Hy[i] = 0.0;
                for (std::size_t j = 0; j < n; ++j) Hy[i] += H[i * n + j] * y[j];
            }
            const double factor = (1.0 + dot(y, Hy) / sy) / sy;
            for (std::size_t i = 0; i < n; ++i)
                for (std::size_t j = 0; j < n; ++j)
                    H[i * n + j] += factor * s[i] * s[j] - (Hy[i] * s[j] + s[i] * Hy[j]) / sy;
        }
        res.x = trial;
        g = g_trial;
        fun = f_trial;
    }
    res.fun = fun;
    return res;
}

struct NelderMeadResult {
    std::vector<double> x;
    double fun = 0.0;
    int iterations = 0;
    int evaluations = 0;
    bool converged = false;
};

template <class Objective>
NelderMeadResult nelder_mead(Objective&& f, std::vector<double> x0, const std::vector<double>& step,
                             double ftol = 1e-10, double xtol = 1e-8, int max_iter = 5000) {
    const double rho = 1.0, chi = 2.0, gamma = 0.5, shrink = 0.5;
    const std::size_t n = x0.size();
    std::vector<std::vector<double>> simplex(n + 1, x0);
    std::vector<double> values(n + 1);
    NelderMeadResult res;
    auto eval = [&](const std::vector<double>& x) {
        ++res.evaluations;
        const double v = f(x);
        return std::isfinite(v) ? v : 1e300;
    };
    for (std::size_t i = 0; i < n; ++i) simplex[i + 1][i] += step[i];
    for (std::size_t i = 0; i <= n; ++i) values[i] = eval(simplex[i]);

    std::vector<std::size_t> order(n + 1);
    std::vector<double> centroid(n), xr(n), xe(n), xc(n);
    for (res.iterations = 0; res.iterations < max_iter; ++res.iterations) {
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](std::size_t a, std::size_t b) { return values[a] < values[b]; });
        const std::size_t best = order.front(), worst = order.back(), second = order[n - 1];

        double f_spread = std::abs(values[worst] - values[best]);
        double x_spread = 0.0;
        for (std::size_t i = 0; i <= n; ++i)
            for (std::size_t j = 0; j < n; ++j)
                x_spread = std::max(x_spread, std::abs(simplex[i][j] - simplex[best][j]));
        if (f_spread <= ftol * (1.0 + std::abs(values[best])) && x_spread <= xtol) {
            res.converged = true;
            break;
        }

        std::fill(centroid.begin(), centroid.end(), 0.0);
        for (std::size_t i = 0; i <= n; ++i) {
            if (i == worst) continue;
            for (std::size_t j = 0; j < n; ++j) centroid[j] += simplex[i][j] / n;
        }
        for (std::size_t j = 0; j < n; ++j) xr[j] = centroid[j] + rho * (centroid[j] - simplex[worst][j]);
        const double fr = eval(xr);
        if (fr < values[best]) {
            for (std::size_t j = 0; j < n; ++j) xe[j] = centroid[j] + chi * (xr[j] - centroid[j]);
            const double fe = eval(xe);
            if (fe < fr) { simplex[worst] = xe; values[worst] = fe; }
            else { simplex[worst] = xr; values[worst] = fr; }
            continue;
        }
        if (fr < values[second]) {
            simplex[worst] = xr;
            values[worst] = fr;
            continue;
        }
        bool accepted = false;
        if (fr < values[worst]) {  // outside contraction
            for (std::size_t j = 0; j < n; ++j) xc[j] = centroid[j] + gamma * (xr[j] - centroid[j]);
            const double fc = eval(xc);
            if (fc <= fr) { simplex[worst] = xc; values[worst] = fc; accepted = true; }
        } else {  // inside contraction
            for (std::size_t j = 0; j < n; ++j) xc[j] = centroid[j] + gamma * (simplex[worst][j] - centroid[j]);
            const double fc = eval(xc);
            if (fc < values[worst]) { simplex[worst] = xc; values[worst] = fc; accepted = true; }
        }
        if (!accepted) {
            for (std::size_t i = 0; i <= n; ++i) {
                if (i == best) continue;
                for (std::size_t j = 0; j < n; ++j)
                    simplex[i][j] = simplex[best][j] + shrink * (simplex[i][j] - simplex[best][j]);
                values[i] = eval(simplex[i]);
            }
        }
    }
    const std::size_t best =
        static_cast<std::size_t>(std::min_element(values.begin(), values.end()) - values.begin());
    res.x = simplex[best];
    res.fun = values[best];
    return res;
}

}  // namespace qe
