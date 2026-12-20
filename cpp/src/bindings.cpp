// Each function hands back a dict of numpy arrays, which pandas turns into a frame without looping over rows.
#include "hormuz/core.hpp"

#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

namespace py = pybind11;
using namespace hormuz;

namespace {

template <typename T>
using CArray = py::array_t<T, py::array::c_style | py::array::forcecast>;

py::dict cfar_py(const CArray<float>& img, const CArray<std::uint8_t>& water, int guard, int background, double k_sigma,
                 double min_background_share, int min_pixels, double pixel_m) {
    if (img.ndim() != 2 || water.ndim() != 2 || img.shape(0) != water.shape(0) || img.shape(1) != water.shape(1))
        throw std::invalid_argument("img and water must be 2-D arrays of the same shape");
    const CfarParams p{guard, background, k_sigma, min_background_share, min_pixels, pixel_m};
    std::vector<Detection> dets;
    {
        py::gil_scoped_release release;  // lets Python threads download the next scene meanwhile
        dets = cfar_detect(img.data(), water.data(), static_cast<int>(img.shape(0)), static_cast<int>(img.shape(1)), p);
    }
    const auto n = static_cast<py::ssize_t>(dets.size());
    py::array_t<double> row(n), col(n), length(n), width(n), orient(n), peak(n), mean(n);
    py::array_t<int> pixels(n);
    for (py::ssize_t i = 0; i < n; ++i) {
        const Detection& d = dets[static_cast<std::size_t>(i)];
        row.mutable_at(i) = d.row; col.mutable_at(i) = d.col; length.mutable_at(i) = d.length_m;
        width.mutable_at(i) = d.width_m; orient.mutable_at(i) = d.orientation_rad; peak.mutable_at(i) = d.peak;
        mean.mutable_at(i) = d.mean; pixels.mutable_at(i) = d.pixels;
    }
    py::dict out;
    out["row"] = row; out["col"] = col; out["pixels"] = pixels; out["length_m"] = length; out["width_m"] = width;
    out["orientation_rad"] = orient; out["peak_db"] = peak; out["mean_db"] = mean;
    return out;
}

py::dict kalman_py(const Matrix& T, const Vector& c, const Matrix& Q, const Matrix& Z, const Vector& d, const Matrix& H,
                   const Vector& a0, const Matrix& P0, const Matrix& y, bool smooth, int burn) {
    const StateSpace ss{T, Q, Z, H, P0, c, d, a0};
    KalmanResult r;
    {
        py::gil_scoped_release release;
        r = kalman(ss, y, smooth, burn);
    }
    py::dict out;
    out["loglik"] = r.loglik; out["predicted"] = r.predicted; out["filtered"] = r.filtered;
    out["filtered_var"] = r.filtered_var; out["smoothed"] = r.smoothed; out["smoothed_var"] = r.smoothed_var;
    out["innovation"] = r.innovation; out["innovation_var"] = r.innovation_var;
    return out;
}

}  // namespace

PYBIND11_MODULE(hormuz_core, m) {
    m.doc() = "C++ core for the Hormuz tanker-flow study";

    m.def("cfar_detect", &cfar_py, py::arg("img"), py::arg("water"), py::arg("guard") = 10, py::arg("background") = 24,
          py::arg("k_sigma") = 5.0, py::arg("min_background_share") = 0.5, py::arg("min_pixels") = 2,
          py::arg("pixel_m") = 20.0);

    m.def("kalman", &kalman_py, py::arg("T"), py::arg("c"), py::arg("Q"), py::arg("Z"), py::arg("d"), py::arg("H"),
          py::arg("a0"), py::arg("P0"), py::arg("y"), py::arg("smooth") = false, py::arg("burn") = 0);

    m.def("particle_filter", [](const Vector& y, const Vector& exposure, double sigma, double x0_mean, double x0_sd,
                                int n_particles, std::uint64_t seed) {
        const ParticleResult r = particle_filter(y, exposure, sigma, x0_mean, x0_sd, n_particles, seed);
        py::dict out;
        out["loglik"] = r.loglik; out["mean"] = r.mean; out["q05"] = r.q05; out["q95"] = r.q95;
        return out;
    }, py::arg("y"), py::arg("exposure"), py::arg("sigma"), py::arg("x0_mean"), py::arg("x0_sd"),
       py::arg("n_particles") = 4000, py::arg("seed") = 7);

    m.def("hamilton_filter", [](const Vector& y, const Vector& mu, const Vector& sigma, const Matrix& transition) {
        const HamiltonResult r = hamilton_filter(y, mu, sigma, transition);
        py::dict out;
        out["loglik"] = r.loglik; out["filtered"] = r.filtered; out["smoothed"] = r.smoothed;
        return out;
    }, py::arg("y"), py::arg("mu"), py::arg("sigma"), py::arg("transition"));

    m.def("ols_hac", [](const Matrix& X, const Vector& y, int lags) {
        const OlsResult r = ols_hac(X, y, lags);
        py::dict out;
        out["beta"] = r.beta; out["se_hac"] = r.se_hac; out["se_ols"] = r.se_ols; out["r2"] = r.r2; out["n"] = r.n;
        return out;
    }, py::arg("X"), py::arg("y"), py::arg("lags"));

    m.def("bootstrap_tstats", [](const std::vector<Matrix>& Xs, const std::vector<Vector>& ys,
                                 const std::vector<int>& coef, const std::vector<int>& lags, int draws, double mean_block,
                                 std::uint64_t seed) {
        py::gil_scoped_release release;
        return bootstrap_tstats(Xs, ys, coef, lags, draws, mean_block, seed);
    }, py::arg("Xs"), py::arg("ys"), py::arg("coef"), py::arg("lags"), py::arg("draws") = 2000,
       py::arg("mean_block") = 20.0, py::arg("seed") = 11);

    m.def("romano_wolf", &romano_wolf, py::arg("t_obs"), py::arg("t_boot"));

    m.def("spa_test", [](const Matrix& d, int draws, double mean_block, std::uint64_t seed) {
        const SpaResult r = spa_test(d, draws, mean_block, seed);
        return py::make_tuple(r.reality_check_p, r.spa_p);
    }, py::arg("d"), py::arg("draws") = 2000, py::arg("mean_block") = 20.0, py::arg("seed") = 13);

    m.def("stationary_bootstrap_indices", &stationary_bootstrap_indices, py::arg("n"), py::arg("mean_block"),
          py::arg("seed"));

    m.def("backtest_threshold", [](const Vector& signal, const Vector& ret, double threshold, int hold, int direction,
                                   double cost_bps, int periods_per_year) {
        const BacktestResult r = backtest_threshold(signal, ret, threshold, hold, direction, cost_bps, periods_per_year);
        py::dict out;
        out["position"] = r.position; out["pnl"] = r.pnl; out["equity"] = r.equity;
        out["sharpe_annual"] = r.sharpe_annual; out["max_drawdown"] = r.max_drawdown; out["trades"] = r.trades;
        return out;
    }, py::arg("signal"), py::arg("ret"), py::arg("threshold") = 1.0, py::arg("hold") = 5, py::arg("direction") = -1,
       py::arg("cost_bps") = 3.0, py::arg("periods_per_year") = 252);
}
