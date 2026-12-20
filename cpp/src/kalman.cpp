// Kalman filter and Rauch-Tung-Striebel smoother for data with gaps.
#include "hormuz/core.hpp"

#include <cmath>
#include <limits>
#include <numbers>
#include <stdexcept>

namespace hormuz {

KalmanResult kalman(const StateSpace& ss, const Matrix& y, bool smooth, int burn) {
    const int n = static_cast<int>(y.rows()), p = static_cast<int>(y.cols()), m = static_cast<int>(ss.T.rows());
    if (ss.Z.rows() != p || ss.Z.cols() != m) throw std::invalid_argument("Z must be p x m");
    // Release builds drop Eigen's own size asserts, so a short d or H would be read past its end.
    if (n < 1 || ss.T.cols() != m || ss.Q.rows() != m || ss.Q.cols() != m || ss.H.rows() != p || ss.H.cols() != p ||
        ss.P0.rows() != m || ss.P0.cols() != m || ss.c.size() != m || ss.d.size() != p || ss.a0.size() != m)
        throw std::invalid_argument("state space sizes disagree, or y is empty");
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const Matrix I = Matrix::Identity(m, m);

    KalmanResult res;
    res.predicted.resize(n, m); res.filtered.resize(n, m); res.filtered_var.resize(n, m);
    res.innovation = Matrix::Constant(n, p, nan); res.innovation_var = Matrix::Constant(n, p, nan);
    std::vector<Matrix> P_pred(n), P_filt(n);

    Vector a = ss.a0;
    Matrix P = ss.P0;
    for (int t = 0; t < n; ++t) {
        res.predicted.row(t) = a.transpose();
        P_pred[t] = P;

        std::vector<int> obs;
        for (int i = 0; i < p; ++i)
            if (std::isfinite(y(t, i))) obs.push_back(i);

        if (!obs.empty()) {
            const int k = static_cast<int>(obs.size());
            Matrix Zt(k, m), Ht(k, k);
            Vector v(k);
            for (int r = 0; r < k; ++r) {
                Zt.row(r) = ss.Z.row(obs[r]);
                v(r) = y(t, obs[r]) - ss.Z.row(obs[r]).dot(a) - ss.d(obs[r]);
                for (int s = 0; s < k; ++s) Ht(r, s) = ss.H(obs[r], obs[s]);
            }
            const Matrix F = Zt * P * Zt.transpose() + Ht;
            const Eigen::LLT<Matrix> llt(F);
            if (llt.info() != Eigen::Success) throw std::runtime_error("innovation covariance not positive definite");
            const Matrix K = P * Zt.transpose() * llt.solve(Matrix::Identity(k, k));
            a = a + K * v;
            // The Joseph form keeps P symmetric and positive, even when the optimiser tries a huge or tiny variance.
            const Matrix IKZ = I - K * Zt;
            P = IKZ * P * IKZ.transpose() + K * Ht * K.transpose();
            if (t >= burn) {
                const double logdet = 2.0 * Matrix(llt.matrixL()).diagonal().array().log().sum();
                res.loglik += -0.5 * (k * std::log(2.0 * std::numbers::pi) + logdet + v.dot(llt.solve(v)));
            }
            for (int r = 0; r < k; ++r) {
                res.innovation(t, obs[r]) = v(r);
                res.innovation_var(t, obs[r]) = F(r, r);
            }
        }
        res.filtered.row(t) = a.transpose();
        res.filtered_var.row(t) = P.diagonal().transpose();
        P_filt[t] = P;
        a = ss.T * a + ss.c;
        P = ss.T * P * ss.T.transpose() + ss.Q;
    }

    if (smooth && n > 0) {
        res.smoothed.resize(n, m); res.smoothed_var.resize(n, m);
        Vector as = res.filtered.row(n - 1).transpose();
        Matrix Ps = P_filt[n - 1];
        res.smoothed.row(n - 1) = as.transpose();
        res.smoothed_var.row(n - 1) = Ps.diagonal().transpose();
        for (int t = n - 2; t >= 0; --t) {
            const Vector af = res.filtered.row(t).transpose();
            const Vector ap = res.predicted.row(t + 1).transpose();
            const Matrix J = P_filt[t] * ss.T.transpose() * P_pred[t + 1].ldlt().solve(I);
            as = af + J * (as - ap);
            Ps = P_filt[t] + J * (Ps - P_pred[t + 1]) * J.transpose();
            res.smoothed.row(t) = as.transpose();
            res.smoothed_var.row(t) = Ps.diagonal().transpose();
        }
    }
    return res;
}

}  // namespace hormuz
