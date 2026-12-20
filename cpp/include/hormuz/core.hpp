// Every function Python can call from hormuz_core is declared here, and bindings.cpp does the wrapping.
#ifndef HORMUZ_CORE_HPP
#define HORMUZ_CORE_HPP

#include <Eigen/Dense>

#include <cstdint>
#include <vector>

namespace hormuz {

using Matrix = Eigen::MatrixXd;
using Vector = Eigen::VectorXd;

// ---------- SAR ship detection ----------

struct CfarParams {
    int guard_radius{10};       // at 20 m a pixel, 10 pixels make 200 m, over half a 330 m VLCC, so a big hull can't leak into its own clutter
    int background_radius{24};  // half-width of the outer box the clutter statistics come from
    double k_sigma{5.0};        // threshold in clutter standard deviations
    double min_background_share{0.5};  // skip pixels whose ring is mostly land or image edge
    int min_pixels{2};
    double pixel_m{20.0};
};

struct Detection {
    double row{0}, col{0};      // intensity-weighted centroid in pixel coordinates
    int pixels{0};
    double length_m{0}, width_m{0}, orientation_rad{0};
    double peak{0}, mean{0};
};

// img is one band in dB and water is 1 over sea, both stored row by row as rows x cols.
std::vector<Detection> cfar_detect(const float* img, const std::uint8_t* water, int rows, int cols, const CfarParams& p);

// ---------- Linear Gaussian state space ----------

// The state moves as x[t+1] = T x[t] + c + eta with eta ~ N(0, Q), and we observe y[t] = Z x[t] + d + eps
// with eps ~ N(0, H), and a NaN in y is a value we never saw, which that step's update leaves out.
struct StateSpace {
    Matrix T, Q, Z, H, P0;
    Vector c, d, a0;
};

struct KalmanResult {
    double loglik{0};
    Matrix predicted;       // n x m, a[t | t-1]
    Matrix filtered;        // n x m, a[t | t]
    Matrix filtered_var;    // n x m, diagonal of P[t | t]
    Matrix smoothed;        // n x m, empty unless smoothing was asked for
    Matrix smoothed_var;    // n x m
    Matrix innovation;      // n x p, NaN where y was missing
    Matrix innovation_var;  // n x p, diagonal of F[t]
};

KalmanResult kalman(const StateSpace& ss, const Matrix& y, bool smooth, int burn);

// ---------- Count model: Poisson observations of a random-walk log intensity ----------

struct ParticleResult {
    double loglik{0};
    Vector mean, q05, q95;  // filtered moments of the log intensity
};

// Each day's count y[t] is Poisson with mean exposure[t] * exp(x[t]), and x[t] walks as x[t-1] + sigma * N(0,1),
// so a NaN count just means no image came in that day.
ParticleResult particle_filter(const Vector& y, const Vector& exposure, double sigma, double x0_mean, double x0_sd,
                               int n_particles, std::uint64_t seed);

// ---------- Regime switching ----------

struct HamiltonResult {
    double loglik{0};
    Matrix filtered;  // n x k, Pr(s[t] = j | y[1..t])
    Matrix smoothed;  // n x k, Kim smoother
};

// y[t] | s[t]=j ~ N(mu[j], sigma[j]^2), transition(i, j) = Pr(s[t] = j | s[t-1] = i).
HamiltonResult hamilton_filter(const Vector& y, const Vector& mu, const Vector& sigma, const Matrix& transition);

// ---------- Regression and resampling inference ----------

struct OlsResult {
    Vector beta, se_hac, se_ols;
    double r2{0};
    int n{0};
};

// Drops every row with a NaN in X or y, then uses Newey-West errors with Bartlett weights out to the given lag.
OlsResult ols_hac(const Matrix& X, const Vector& y, int lags);

std::vector<int> stationary_bootstrap_indices(int n, double mean_block, std::uint64_t seed);

// Resamples K regressions on one shared time axis with a single stationary bootstrap, so the dependence between
// them survives, and gives back B x K centred t-statistics for coefficient coef[k] of regression k. Each regression
// keeps its own Newey-West lag count, since local projections at longer horizons need more.
Matrix bootstrap_tstats(const std::vector<Matrix>& Xs, const std::vector<Vector>& ys, const std::vector<int>& coef,
                        const std::vector<int>& lags, int draws, double mean_block, std::uint64_t seed);

// Stepdown p-values after Romano and Wolf, for two-sided tests.
Vector romano_wolf(const Vector& t_obs, const Matrix& t_boot);

struct SpaResult {
    double reality_check_p{1};
    double spa_p{1};
};

// Each column of d (n x K) is one candidate's performance minus the benchmark's, and higher is better.
SpaResult spa_test(const Matrix& d, int draws, double mean_block, std::uint64_t seed);

// ---------- Backtest ----------

struct BacktestResult {
    Vector position, pnl, equity;
    double sharpe_annual{0}, max_drawdown{0};
    int trades{0};
};

// When |signal| goes over threshold we take direction * sign(signal) and hold it for `hold` periods without
// stacking trades. ret[t] is what we earn from the close of t to the close of t+1.
BacktestResult backtest_threshold(const Vector& signal, const Vector& ret, double threshold, int hold, int direction,
                                  double cost_bps, int periods_per_year);

}  // namespace hormuz

#endif  // HORMUZ_CORE_HPP
