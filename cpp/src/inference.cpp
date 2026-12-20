// OLS with HAC errors, the stationary bootstrap and the multiple testing fixes that run on top of it.
#include "hormuz/core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>

namespace hormuz {

OlsResult ols_hac(const Matrix& X, const Vector& y, int lags) {
    if (y.size() != X.rows()) throw std::invalid_argument("y and X need the same number of rows");
    std::vector<int> keep;
    for (int t = 0; t < X.rows(); ++t)
        if (std::isfinite(y(t)) && X.row(t).allFinite()) keep.push_back(t);
    const int n = static_cast<int>(keep.size()), k = static_cast<int>(X.cols());
    if (n <= k) throw std::invalid_argument("fewer usable rows than regressors");

    Matrix Xc(n, k);
    Vector yc(n);
    for (int i = 0; i < n; ++i) { Xc.row(i) = X.row(keep[i]); yc(i) = y(keep[i]); }

    const Matrix XtX = Xc.transpose() * Xc;
    const Eigen::LDLT<Matrix> ldlt(XtX);
    // An all-zero column (a window with no images) would otherwise give beta 0 and se 0, so t = NaN. LDLT's solve
    // quietly zeroes a dead pivot, and rcond() misses it, so look at the pivots themselves.
    const Vector D = ldlt.vectorD().cwiseAbs();
    if (ldlt.info() != Eigen::Success || D.minCoeff() <= 1e-12 * D.maxCoeff())
        throw std::invalid_argument("regressors are collinear");
    const Matrix XtX_inv = ldlt.solve(Matrix::Identity(k, k));
    OlsResult r;
    r.beta = ldlt.solve(Xc.transpose() * yc);
    const Vector u = yc - Xc * r.beta;

    // Newey-West adds the Bartlett weighted autocovariances of the scores to their outer products.
    const Matrix Xu = Xc.array().colwise() * u.array();
    Matrix S = Xu.transpose() * Xu;
    for (int l = 1; l <= lags && l < n; ++l) {
        const double w = 1.0 - static_cast<double>(l) / (lags + 1);
        const Matrix G = Xu.bottomRows(n - l).transpose() * Xu.topRows(n - l);
        S += w * (G + G.transpose());
    }
    // No n/(n-k) factor here, statsmodels leaves it out by default too and check_core.py compares against it.
    r.se_hac = (XtX_inv * S * XtX_inv).diagonal().cwiseSqrt();
    const double s2 = u.squaredNorm() / (n - k);
    r.se_ols = (s2 * XtX_inv).diagonal().cwiseSqrt();
    r.r2 = 1.0 - u.squaredNorm() / (yc.array() - yc.mean()).square().sum();
    r.n = n;
    return r;
}

// Draw b of run `seed` gets a stream of its own. With seed + b, seeds 7 and 8 shared all but one of their draws.
static std::uint64_t stream(std::uint64_t seed, std::uint64_t b) {
    std::uint64_t z = seed * 0x9E3779B97F4A7C15ULL + b + 0x632BE59BD9B4E019ULL;  // splitmix64
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
}

std::vector<int> stationary_bootstrap_indices(int n, double mean_block, std::uint64_t seed) {
    if (n < 1 || !(mean_block >= 1)) throw std::invalid_argument("need n >= 1 and mean_block >= 1");
    std::mt19937_64 rng(seed);
    std::uniform_int_distribution<int> start(0, n - 1);
    std::bernoulli_distribution new_block(1.0 / mean_block);
    std::vector<int> idx(n);
    idx[0] = start(rng);
    for (int t = 1; t < n; ++t) idx[t] = new_block(rng) ? start(rng) : (idx[t - 1] + 1) % n;
    return idx;
}

Matrix bootstrap_tstats(const std::vector<Matrix>& Xs, const std::vector<Vector>& ys, const std::vector<int>& coef,
                        const std::vector<int>& lags, int draws, double mean_block, std::uint64_t seed) {
    const int K = static_cast<int>(Xs.size());
    if (ys.size() != Xs.size() || coef.size() != Xs.size() || lags.size() != Xs.size())
        throw std::invalid_argument("Xs, ys, coef and lags must match");
    if (K == 0 || draws < 1 || !(mean_block >= 1)) throw std::invalid_argument("need regressions, draws >= 1, mean_block >= 1");
    const int n = static_cast<int>(Xs[0].rows());
    for (int k = 0; k < K; ++k) {
        if (Xs[k].rows() != n || ys[k].size() != n) throw std::invalid_argument("all regressions must share one time axis");
        if (coef[k] < 0 || coef[k] >= Xs[k].cols()) throw std::invalid_argument("coef index out of range");
    }

    Vector beta_hat(K);
    for (int k = 0; k < K; ++k) beta_hat(k) = ols_hac(Xs[k], ys[k], lags[k]).beta(coef[k]);

    Matrix out(draws, K);
#pragma omp parallel for schedule(dynamic, 8)
    for (int b = 0; b < draws; ++b) {
        // Every test reuses the same index draw in a replication, which keeps the correlation between tests that Romano-Wolf relies on.
        const std::vector<int> idx = stationary_bootstrap_indices(n, mean_block, stream(seed, b));
        for (int k = 0; k < K; ++k) {
            Matrix Xb(n, Xs[k].cols());
            Vector yb(n);
            for (int t = 0; t < n; ++t) { Xb.row(t) = Xs[k].row(idx[t]); yb(t) = ys[k](idx[t]); }
            // A throw can't leave an OpenMP loop, it kills the process. A draw that can't be fitted becomes NaN
            // and romano_wolf counts it against us.
            try {
                const OlsResult r = ols_hac(Xb, yb, lags[k]);
                out(b, k) = (r.beta(coef[k]) - beta_hat(k)) / r.se_hac(coef[k]);
            } catch (const std::exception&) {
                out(b, k) = std::numeric_limits<double>::quiet_NaN();
            }
        }
    }
    return out;
}

Vector romano_wolf(const Vector& t_obs, const Matrix& t_boot) {
    const int K = static_cast<int>(t_obs.size()), B = static_cast<int>(t_boot.rows());
    if (t_boot.cols() != K || B < 1) throw std::invalid_argument("t_boot must be draws x tests");
    if (!t_obs.allFinite()) throw std::invalid_argument("an observed t is NaN or infinite");
    std::vector<int> order(K);
    std::iota(order.begin(), order.end(), 0);
    std::sort(order.begin(), order.end(), [&](int a, int b) { return std::abs(t_obs(a)) > std::abs(t_obs(b)); });

    // suffix_max(b, s) is the largest |t*| among the tests still left at step s.
    Matrix suffix_max(B, K);
    for (int b = 0; b < B; ++b) {
        double m = 0;
        for (int s = K - 1; s >= 0; --s) {
            const double v = t_boot(b, order[s]);
            m = std::max(m, std::isfinite(v) ? std::abs(v) : std::numeric_limits<double>::infinity());
            suffix_max(b, s) = m;
        }
    }
    Vector adj(K);
    double running = 0;
    for (int s = 0; s < K; ++s) {
        const double a = std::abs(t_obs(order[s]));
        const double exceed = (suffix_max.col(s).array() >= a).cast<double>().sum();
        running = std::max(running, (1.0 + exceed) / (B + 1.0));
        adj(order[s]) = running;
    }
    return adj;
}

SpaResult spa_test(const Matrix& d, int draws, double mean_block, std::uint64_t seed) {
    const int n = static_cast<int>(d.rows()), K = static_cast<int>(d.cols());
    // log(log n) needs n >= 3, and the checks have to run before the parallel loop, where a throw kills the process.
    if (n < 3 || K < 1 || draws < 1 || !(mean_block >= 1) || !d.allFinite())
        throw std::invalid_argument("spa_test needs a finite n x K matrix with n >= 3, draws >= 1, mean_block >= 1");
    const Vector dbar = d.colwise().mean().transpose();
    Matrix boot(draws, K);
#pragma omp parallel for schedule(static)
    for (int b = 0; b < draws; ++b) {
        const std::vector<int> idx = stationary_bootstrap_indices(n, mean_block, stream(seed, b));
        Vector s = Vector::Zero(K);
        for (const int t : idx) s += d.row(t).transpose();
        boot.row(b) = (s / n).transpose();
    }
    const double rn = std::sqrt(static_cast<double>(n));
    const Vector centred_mean = boot.colwise().mean().transpose();
    Vector omega(K);
    for (int k = 0; k < K; ++k)
        omega(k) = std::max(rn * std::sqrt((boot.col(k).array() - centred_mean(k)).square().mean()), 1e-12);

    // Hansen's consistent recentring, so a clearly bad candidate can't inflate the null.
    const double cut = std::sqrt(2.0 * std::log(std::log(static_cast<double>(n))));
    Vector mu(K);
    for (int k = 0; k < K; ++k) mu(k) = rn * dbar(k) / omega(k) >= -cut ? dbar(k) : 0.0;

    const double rc_stat = rn * dbar.maxCoeff();
    const double spa_stat = std::max(0.0, (rn * dbar.array() / omega.array()).maxCoeff());
    double rc_hits = 0, spa_hits = 0;
    for (int b = 0; b < draws; ++b) {
        const Vector z = boot.row(b).transpose();
        rc_hits += rn * (z - dbar).maxCoeff() >= rc_stat;
        spa_hits += std::max(0.0, (rn * (z - mu).array() / omega.array()).maxCoeff()) >= spa_stat;
    }
    return {rc_hits / draws, spa_hits / draws};
}

BacktestResult backtest_threshold(const Vector& signal, const Vector& ret, double threshold, int hold, int direction,
                                  double cost_bps, int periods_per_year) {
    const int n = static_cast<int>(signal.size());
    if (ret.size() != n) throw std::invalid_argument("signal and ret must match");
    BacktestResult r;
    r.position = Vector::Zero(n); r.pnl = Vector::Zero(n); r.equity = Vector::Zero(n);
    const double cost = cost_bps * 1e-4;
    double current = 0, prev = 0, equity = 0, peak = 0;
    int left = 0;
    for (int t = 0; t < n; ++t) {
        if (left > 0) {
            --left;
        } else if (std::isfinite(signal(t)) && std::abs(signal(t)) > threshold) {
            current = direction * (signal(t) > 0 ? 1.0 : -1.0);
            left = hold - 1;
            ++r.trades;
        } else {
            current = 0;
        }
        r.position(t) = current;
        const double gross = std::isfinite(ret(t)) ? current * ret(t) : 0.0;
        r.pnl(t) = gross - cost * std::abs(current - prev);
        prev = current;
        equity += r.pnl(t);
        r.equity(t) = equity;
        peak = std::max(peak, equity);
        r.max_drawdown = std::max(r.max_drawdown, peak - equity);
    }
    const double mean = r.pnl.mean();
    const double sd = std::sqrt((r.pnl.array() - mean).square().sum() / std::max(1, n - 1));
    r.sharpe_annual = sd > 0 ? mean / sd * std::sqrt(static_cast<double>(periods_per_year)) : 0.0;
    return r;
}

}  // namespace hormuz
