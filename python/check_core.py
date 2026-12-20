"""Checks the C++ core against statsmodels on synthetic data and stops at the first mismatch."""
import numpy as np
import statsmodels.api as sm

import hormuz_core as hc

rng = np.random.default_rng(42)


def kalman_vs_statsmodels():
    n = 400
    level = np.cumsum(rng.normal(0, 0.3, n))
    y = level + rng.normal(0, 1.0, n)
    y[rng.choice(n, 40, replace=False)] = np.nan  # gaps like the days with no satellite pass
    s2_irr, s2_lvl, a0, p0 = 1.1, 0.08, 0.0, 10.0
    mod = sm.tsa.UnobservedComponents(y, "local level")
    mod.ssm.initialize_known(np.array([a0]), np.array([[p0]]))
    ll_sm = mod.loglike(np.array([s2_irr, s2_lvl]))
    one = np.eye(1)
    r = hc.kalman(one, np.zeros(1), s2_lvl * one, one, np.zeros(1), s2_irr * one, np.array([a0]), p0 * one,
                  y.reshape(-1, 1), True, mod.loglikelihood_burn)  # statsmodels drops the first step even with a known start
    res = mod.smooth(np.array([s2_irr, s2_lvl]))
    assert abs(r["loglik"] - ll_sm) < 1e-6, (r["loglik"], ll_sm)
    assert np.allclose(r["smoothed"][:, 0], res.smoothed_state[0], atol=1e-8)
    print(f"kalman   loglik {r['loglik']:.6f} vs statsmodels {ll_sm:.6f}, smoothed states match")


def hac_vs_statsmodels():
    n = 500
    x = np.cumsum(rng.normal(size=n)) * 0.1
    e = np.convolve(rng.normal(size=n + 5), np.ones(6) / 6, mode="valid")  # MA(5) errors, the case HAC exists for
    y = 0.5 + 0.8 * x + e
    X = np.column_stack([np.ones(n), x])
    r = hc.ols_hac(X, y, 8)
    fit = sm.OLS(y, X).fit(cov_type="HAC", cov_kwds={"maxlags": 8})
    assert np.allclose(r["beta"], fit.params, atol=1e-10)
    assert np.allclose(r["se_hac"], fit.bse, rtol=1e-8), (r["se_hac"], fit.bse)
    print(f"ols_hac  se {r['se_hac']} vs statsmodels {fit.bse}")


def hamilton_vs_statsmodels():
    n = 600
    s = np.zeros(n, dtype=int)
    for t in range(1, n):
        s[t] = s[t - 1] if rng.random() < 0.97 else 1 - s[t - 1]
    y = np.where(s == 0, rng.normal(0.05, 0.5, n), rng.normal(-0.2, 2.0, n))
    mod = sm.tsa.MarkovRegression(y, k_regimes=2, switching_variance=True)
    fit = mod.fit(disp=False)
    p = dict(zip(mod.param_names, fit.params))
    P = np.array([[p["p[0->0]"], 1 - p["p[0->0]"]], [p["p[1->0]"], 1 - p["p[1->0]"]]])
    mu = np.array([p["const[0]"], p["const[1]"]])
    sig = np.sqrt([p["sigma2[0]"], p["sigma2[1]"]])
    r = hc.hamilton_filter(y, mu, sig, P)
    assert abs(r["loglik"] - fit.llf) < 1e-6, (r["loglik"], fit.llf)
    assert np.allclose(r["smoothed"][:, 0], fit.smoothed_marginal_probabilities[:, 0], atol=1e-6)
    print(f"hamilton loglik {r['loglik']:.6f} vs statsmodels {fit.llf:.6f}, smoothed probabilities match")


def bootstrap_size():
    # With no real effect in the data, Romano-Wolf should reject in about 5% of runs, which is 2 of our 40.
    n, K, reps, rejections = 300, 4, 40, 0
    for rep in range(reps):
        x = rng.normal(size=n)
        Xs = [np.column_stack([np.ones(n), x]) for _ in range(K)]
        ys = [rng.normal(size=n) for _ in range(K)]
        t_obs = np.array([hc.ols_hac(X, yk, 5)["beta"][1] / hc.ols_hac(X, yk, 5)["se_hac"][1] for X, yk in zip(Xs, ys)])
        tb = hc.bootstrap_tstats(Xs, ys, [1] * K, [5] * K, 499, 10.0, 1000 + rep)
        rejections += (hc.romano_wolf(t_obs, tb) < 0.05).any()
    print(f"romano-wolf family-wise rejections under the null: {rejections}/{reps}")
    assert rejections <= 6  # 6 leaves room for Monte Carlo noise, and a broken test would still go over it


if __name__ == "__main__":
    kalman_vs_statsmodels()
    hac_vs_statsmodels()
    hamilton_vs_statsmodels()
    bootstrap_size()
    print("all cross-checks passed")
