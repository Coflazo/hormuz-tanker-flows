// The two filters that are not linear Gaussian, a particle filter for the daily counts and Hamilton's filter with Kim's smoother.
#include "hormuz/core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <random>
#include <stdexcept>

namespace hormuz {
namespace {

double log_sum_exp(const Vector& v) {
    const double mx = v.maxCoeff();
    return mx + std::log((v.array() - mx).exp().sum());
}

// With a few thousand particles a full sort every step is fast enough, so the weighted quantile just sorts.
double weighted_quantile(const Vector& x, const Vector& w, std::vector<int>& order, double q) {
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return x(a) < x(b); });
    double acc = 0;
    for (const int i : order) {
        acc += w(i);
        if (acc >= q) return x(i);
    }
    return x(order.back());
}

}  // namespace

ParticleResult particle_filter(const Vector& y, const Vector& exposure, double sigma, double x0_mean, double x0_sd,
                               int n_particles, std::uint64_t seed) {
    const int n = static_cast<int>(y.size());
    if (exposure.size() != n) throw std::invalid_argument("exposure must match y");
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::uniform_real_distribution<double> unif(0.0, 1.0);

    Vector x(n_particles), logw = Vector::Zero(n_particles), resampled(n_particles);
    for (int i = 0; i < n_particles; ++i) x(i) = x0_mean + x0_sd * gauss(rng);
    std::vector<int> order(n_particles);

    ParticleResult res;
    res.mean.resize(n); res.q05.resize(n); res.q95.resize(n);
    for (int t = 0; t < n; ++t) {
        if (t > 0)
            for (int i = 0; i < n_particles; ++i) x(i) += sigma * gauss(rng);

        if (std::isfinite(y(t)) && exposure(t) > 0) {
            const double lg = std::lgamma(y(t) + 1.0);
            Vector inc(n_particles);
            for (int i = 0; i < n_particles; ++i) {
                const double lam = exposure(t) * std::exp(x(i));
                inc(i) = y(t) * std::log(lam) - lam - lg;
            }
            // This step adds the predictive density to the likelihood, and that uses the weights as they were before the update.
            res.loglik += log_sum_exp(logw + inc) - log_sum_exp(logw);
            logw += inc;
        }
        const double lse = log_sum_exp(logw);
        const Vector w = (logw.array() - lse).exp();
        res.mean(t) = w.dot(x);
        res.q05(t) = weighted_quantile(x, w, order, 0.05);
        res.q95(t) = weighted_quantile(x, w, order, 0.95);

        // Resample systematically when the effective sample size drops under half the particles.
        if (1.0 / w.squaredNorm() < 0.5 * n_particles) {
            const double u0 = unif(rng) / n_particles;
            double cum = w(0);
            int j = 0;
            for (int i = 0; i < n_particles; ++i) {
                const double u = u0 + static_cast<double>(i) / n_particles;
                while (u > cum && j < n_particles - 1) cum += w(++j);
                resampled(i) = x(j);
            }
            x = resampled;
            logw.setZero();
        }
    }
    return res;
}

HamiltonResult hamilton_filter(const Vector& y, const Vector& mu, const Vector& sigma, const Matrix& transition) {
    const int n = static_cast<int>(y.size()), k = static_cast<int>(mu.size());
    if (transition.rows() != k || transition.cols() != k || sigma.size() != k)
        throw std::invalid_argument("mu, sigma and transition sizes disagree");

    // The chain starts in its ergodic distribution, the pi with pi = pi P whose entries add up to one.
    Matrix A(k + 1, k);
    A.topRows(k) = Matrix::Identity(k, k) - transition.transpose();
    A.row(k).setOnes();
    Vector rhs = Vector::Zero(k + 1);
    rhs(k) = 1.0;
    Vector prob = A.colPivHouseholderQr().solve(rhs);

    HamiltonResult res;
    res.filtered.resize(n, k);
    Matrix predicted(n, k);
    for (int t = 0; t < n; ++t) {
        const Vector pred = t == 0 ? prob : Vector(transition.transpose() * prob);
        predicted.row(t) = pred.transpose();
        if (std::isfinite(y(t))) {
            Vector joint(k);
            for (int j = 0; j < k; ++j) {
                const double z = (y(t) - mu(j)) / sigma(j);
                joint(j) = pred(j) * std::exp(-0.5 * z * z) / (sigma(j) * std::sqrt(2.0 * std::numbers::pi));
            }
            const double f = joint.sum();
            res.loglik += std::log(f);
            prob = joint / f;
        } else {
            prob = pred;
        }
        res.filtered.row(t) = prob.transpose();
    }

    res.smoothed.resize(n, k);
    res.smoothed.row(n - 1) = res.filtered.row(n - 1);
    for (int t = n - 2; t >= 0; --t) {
        const Vector ratio = res.smoothed.row(t + 1).transpose().cwiseQuotient(predicted.row(t + 1).transpose());
        res.smoothed.row(t) = res.filtered.row(t).cwiseProduct((transition * ratio).transpose());
    }
    return res;
}

}  // namespace hormuz
