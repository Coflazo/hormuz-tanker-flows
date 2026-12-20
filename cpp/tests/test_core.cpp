// Known-answer checks for the core, and python/check_core.py covers the rest against statsmodels.
#include "hormuz/core.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <stdexcept>

using namespace hormuz;

namespace {

int failures = 0;

void check(bool ok, const char* what) {
    std::printf("%s  %s\n", ok ? "pass" : "FAIL", what);
    if (!ok) ++failures;
}

void test_cfar() {
    const int rows = 200, cols = 200;
    std::mt19937_64 rng(1);
    std::normal_distribution<float> sea(-20.0f, 1.5f);
    std::vector<float> img(rows * cols);
    std::vector<std::uint8_t> water(rows * cols, 1);
    for (auto& v : img) v = sea(rng);
    // A 15 x 3 pixel hull, 300 m long at 20 m pixels, lying along the columns.
    for (int r = 99; r <= 101; ++r)
        for (int c = 90; c < 105; ++c) img[r * cols + c] = 0.0f;
    // Bright land in the corner must be ignored because it is masked out.
    for (int r = 0; r < 40; ++r)
        for (int c = 0; c < 40; ++c) { img[r * cols + c] = 5.0f; water[r * cols + c] = 0; }
    const auto dets = cfar_detect(img.data(), water.data(), rows, cols, CfarParams{});
    check(dets.size() == 1, "cfar finds exactly the one hull");
    if (!dets.empty()) {
        check(std::abs(dets[0].row - 100) < 1 && std::abs(dets[0].col - 97) < 1, "cfar centroid on the hull");
        check(std::abs(dets[0].length_m - 300) < 1, "cfar length is 300 m");
        check(std::abs(dets[0].width_m - 60) < 1, "cfar width is 60 m");
    }
    // A bright bridge on the last 3 columns must not stretch the hull.
    for (int r = 99; r <= 101; ++r)
        for (int c = 102; c < 105; ++c) img[r * cols + c] = 10.0f;
    const auto bright = cfar_detect(img.data(), water.data(), rows, cols, CfarParams{});
    check(bright.size() == 1 && std::abs(bright[0].length_m - 300) < 1, "cfar length ignores a bright bridge");
}

template <class F>
bool throws(F f) {
    try { f(); } catch (const std::invalid_argument&) { return true; }
    return false;
}

void test_kalman() {
    // With almost no measurement noise the filter has to follow the data exactly.
    const int n = 50;
    Matrix y(n, 1);
    for (int t = 0; t < n; ++t) y(t, 0) = std::sin(0.3 * t);
    StateSpace ss{Matrix::Identity(1, 1), Matrix::Constant(1, 1, 1.0), Matrix::Identity(1, 1),
                  Matrix::Constant(1, 1, 1e-10), Matrix::Constant(1, 1, 1e6), Vector::Zero(1), Vector::Zero(1),
                  Vector::Zero(1)};
    const auto r = kalman(ss, y, true, 0);
    check((r.filtered - y).cwiseAbs().maxCoeff() < 1e-4, "kalman tracks noiseless data");
    y(10, 0) = std::nan("");
    const auto g = kalman(ss, y, true, 0);
    check(std::isnan(g.innovation(10, 0)) && std::isfinite(g.smoothed(10, 0)), "kalman skips a missing value and smooths across it");
}

void test_ols_and_rw() {
    Matrix X(100, 2);
    Vector y(100);
    for (int t = 0; t < 100; ++t) { X(t, 0) = 1; X(t, 1) = t; y(t) = 1 + 2 * t; }
    const auto r = ols_hac(X, y, 5);
    check(std::abs(r.beta(0) - 1) < 1e-8 && std::abs(r.beta(1) - 2) < 1e-8, "ols recovers an exact line");
    const Vector t_obs = (Vector(3) << 10, 0.1, -3).finished();
    // Every null draw is 5: it never beats |10| but always beats |0.1| and |-3|.
    const Vector p = romano_wolf(t_obs, Matrix::Constant(999, 3, 5.0));
    check(std::abs(p(0) - 0.001) < 1e-12, "romano-wolf floor is 1/(B+1)");
    check(p(1) == 1.0 && p(2) == 1.0, "romano-wolf gives p=1 when the null draw always exceeds");
    const Vector nan_t = (Vector(2) << std::numeric_limits<double>::quiet_NaN(), 0.5).finished();
    check(throws([&] { romano_wolf(nan_t, Matrix::Ones(99, 2)); }), "romano-wolf refuses a NaN t");
    Matrix nan_draws = Matrix::Constant(99, 1, 0.1);
    nan_draws(0, 0) = std::numeric_limits<double>::quiet_NaN();
    check(std::abs(romano_wolf(Vector::Constant(1, 1.0), nan_draws)(0) - 0.02) < 1e-12, "a NaN draw counts as exceeding");
    check(throws([&] { ols_hac(X, Vector::Ones(5), 1); }), "ols refuses y shorter than X");
    Matrix Xz = X;
    Xz.col(1).setZero();
    check(throws([&] { ols_hac(Xz, y, 1); }), "ols refuses an all-zero regressor");
    check(throws([&] { spa_test(Matrix(0, 1), 99, 5.0, 1); }), "spa refuses an empty sample");
    check(throws([&] { stationary_bootstrap_indices(0, 5.0, 1); }), "bootstrap refuses n = 0");
}

void test_hamilton() {
    // Identical regimes carry no information, so the filter must sit on the ergodic probabilities.
    Vector y = Vector::LinSpaced(30, -1, 1);
    const Matrix P = (Matrix(2, 2) << 0.9, 0.1, 0.3, 0.7).finished();
    const auto r = hamilton_filter(y, Vector::Zero(2), Vector::Ones(2), P);
    check(std::abs(r.filtered(29, 0) - 0.75) < 1e-9, "hamilton returns ergodic probabilities when regimes match");
    // y = 4 sits 40 sd from both regimes, so every density underflows in linear space.
    const auto far = hamilton_filter((Vector(3) << 0, 4, 0).finished(), Vector::Zero(2), Vector::Constant(2, 0.1), P);
    check(std::isfinite(far.loglik) && far.smoothed.allFinite(), "hamilton survives a point far from every regime");
    const Matrix absorbing = (Matrix(2, 2) << 1, 0, 0.5, 0.5).finished();
    const auto ab = hamilton_filter(y, Vector::Zero(2), Vector::Ones(2), absorbing);
    check(ab.smoothed.allFinite(), "hamilton smoother handles a regime it can't reach");
}

void test_particle() {
    const int n = 300;
    Vector y(n), e = Vector::Ones(n);
    std::mt19937_64 rng(3);
    std::poisson_distribution<int> pois(40.0);
    for (int t = 0; t < n; ++t) y(t) = pois(rng);
    const auto r = particle_filter(y, e, 0.01, 0.0, 3.0, 4000, 5);
    check(std::abs(std::exp(r.mean(n - 1)) - 40.0) < 4.0, "particle filter finds a constant Poisson rate");
}

void test_backtest() {
    const Vector s = (Vector(6) << -2, 0, 0, 0, 3, 0).finished();
    const Vector ret = Vector::Constant(6, 0.01);
    const auto r = backtest_threshold(s, ret, 1.0, 2, -1, 10.0, 252);
    const Vector expect_pos = (Vector(6) << 1, 1, 0, 0, -1, -1).finished();
    check(r.position.isApprox(expect_pos), "backtest positions follow the rule");
    check(std::abs(r.pnl(0) - (0.01 - 0.001)) < 1e-12 && std::abs(r.pnl(4) - (-0.01 - 0.001)) < 1e-12, "backtest charges costs on entry");
    check(r.trades == 2, "backtest counts two trades");
}

}  // namespace

int main() {
    test_cfar();
    test_kalman();
    test_ols_and_rw();
    test_hamilton();
    test_particle();
    test_backtest();
    std::printf("%d failure(s)\n", failures);
    return failures == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
}
