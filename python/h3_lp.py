"""H3: local projections of five price outcomes on the standardised flow surprise, with Romano-Wolf over all 20 tests.

The surprise is known at the close of day t, so each outcome is measured from that close to the close h trading
days later. Controls and lags follow prereg/PREREGISTRATION.md with amendment A1. `calibration` runs on 2019-2025
with every price after 2025 masked, `holdout` runs once on 2026 and is logged with its commit.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd

import hormuz_core as hc
from config import CALIBRATION, HOLDOUT, INTERIM, RESULTS, open_holdout

HORIZONS = [1, 5, 10, 20]
DRAWS, BLOCK, SEED = 2000, 20.0, 20261216
PERM_BLOCK = 20
TRIM = 0.15
# sup-Wald critical values for one tested coefficient with 15% trimming, Andrews (1993) as corrected in 2003.
SUPW_CRIT = {0.10: 7.12, 0.05: 8.68, 0.01: 12.16}
# The prereg expects a negative surprise to raise the first four, so their slope should be negative. Tankers go
# either way. -1 means a one-sided test against beta < 0, and 0 a two-sided one.
SIGN = {"brent": -1, "dfl": -1, "ovx": -1, "crack": -1, "tankers": 0}
P_LA = 5  # lags of the shock and of every control in the lag-augmented regression
WTI_END = "2024-04-05"  # EIA's NYMEX futures files stop here (amendment A1)


def outcomes(p, drop_roll=False):
    """Each outcome as a running level, so the h-day response is a plain difference of two levels, plus a running
    count of the days whose change is truly unknown. A window that crosses one of those has no response."""
    # Spread changes on roll days are missing on purpose (amendment A1), the roll jump is not a market move, so
    # they add nothing. If Dated Brent didn't print on a roll day, though, we don't know the Brent move that day.
    brent = p.brent_ret.mask(p.roll) if drop_roll else p.brent_ret
    chg = {"brent": brent, "dfl": p.dfl_chg, "ovx": p.ovx.ffill().diff(), "crack": p.crack_chg, "tankers": p.tanker_ret}
    unknown = {"brent": p.brent_ret.isna() & ~p.roll if drop_roll else p.brent_ret.isna(), "dfl": p.dfl_chg.isna() & ~p.roll,
               "ovx": p.ovx.isna(), "crack": p.crack_chg.isna() & ~p.roll, "tankers": p.tanker_ret.isna()}
    level = pd.DataFrame({k: c.fillna(0).cumsum() for k, c in chg.items()}, index=p.index)
    gaps = pd.DataFrame({k: g.astype(int).cumsum() for k, g in unknown.items()}, index=p.index)
    return level, gaps


def wti_rolls(idx):
    """CL expires 3 business days before the 25th, or 4 when the 25th is on a weekend, and this returns the trading
    day after. On those days the median C1-C4 move was 0.29 in 2019-2024, against 0.09 to 0.14 a day or two away."""
    out = []
    for m in pd.period_range(idx[0], idx[-1], freq="M"):
        d25 = pd.Timestamp(m.year, m.month, 25)
        after = idx[idx > d25 - pd.offsets.BDay(3 if d25.weekday() < 5 else 4)]
        if len(after):
            out.append(after[0])
    return pd.DatetimeIndex(out)


def wti_panel(p):
    """For the A1 check I swap in the EIA WTI C1-C4 change as the outcome and its C1-C2 level as the control, where
    dfl was before."""
    live = p.index <= pd.Timestamp(WTI_END)
    c14 = p.wti_c1c4.ffill().diff().where(live)
    c14[p.index.isin(wti_rolls(p.index))] = 0.0
    return p.assign(dfl_chg=c14, dfl=p.wti_c1c2.ffill().where(live))


def surprise(aoi, idx, variant=""):
    f = pd.read_parquet(INTERIM / f"flow_{aoi}{variant}.parquet")
    f = f[f.surprise.notna()]
    # Images that turn usable on an exchange holiday count on the next trading day.
    pos = idx.searchsorted(f.available.values)
    f = f[pos < len(idx)].assign(t=idx[pos[pos < len(idx)]])
    # Saturday and Sunday images go to Monday too. Their mean would shrink the spread to 1/sqrt(k), so sum / sqrt(k)
    # keeps the surprise at unit variance.
    s = f.groupby("t").surprise.agg(lambda x: x.sum() / np.sqrt(len(x)))
    return s.reindex(idx).fillna(0.0), s.reindex(idx).notna()


def designs(p, s, start, end, drop_roll=False):
    """One (X, y) pair per outcome and horizon, all on the same daily axis so the bootstrap can share draws."""
    Y, gaps = outcomes(p, drop_roll)
    Y.loc[Y.index > pd.Timestamp(end)] = np.nan  # the calibration run must not see a single holdout price
    rows = (p.index >= pd.Timestamp(start)) & (p.index <= pd.Timestamp(end))
    if drop_roll:
        rows &= ~p.roll.to_numpy()
    ctrl = pd.DataFrame({"gpr_chg": p.gpr_chg, "ovx_chg": p.ovx_chg, "dfl": p.dfl, "dxy_ret": p.dxy_ret,
                         "tnx_chg": p.tnx_chg}, index=p.index)
    out = []
    for name in Y:
        dy = Y[name].diff()
        lags = pd.concat({f"dy_{j}": dy.shift(j) for j in range(5)}, axis=1)
        c = ctrl.drop(columns="ovx_chg") if name == "ovx" else ctrl  # for OVX the first own lag is that control
        X = pd.concat([pd.Series(1.0, index=p.index, name="const"), s.rename("surprise"),
                       s.shift(1).rename("surprise_lag"), lags, c], axis=1)
        # With lags of every variable in, plain White errors work at every horizon (Montiel Olea and Plagborg-Moller,
        # 2021). When dfl is the outcome I leave its level lags out, as its own lags already carry them and the
        # design would go singular.
        aug = [("surprise", s), *((k, v) for k, v in c.items() if k != name)]
        extra = pd.concat({f"{k}_l{j}": v.shift(j) for k, v in aug
                           for j in range(1, P_LA + 1) if (k, j) != ("surprise", 1)}, axis=1)
        X_la = pd.concat([X, extra], axis=1)
        for h in HORIZONS:
            y = (Y[name].shift(-h) - Y[name]).where(gaps[name].shift(-h) == gaps[name])
            out.append({"outcome": name, "h": h, "X": X[rows].to_numpy(float), "y": y[rows].to_numpy(float),
                        "X_la": X_la[rows].to_numpy(float), "lags": h + 5, "cols": list(X.columns)})
    return out


def directed(t, sign):
    """The statistic the test rejects on: -t for an expected negative slope (cut at 0), |t| for a two-sided one."""
    return np.abs(t) if sign == 0 else np.maximum(-t, 0.0)


def permutation_p(tests, s_win, beta_obs, seed=SEED):
    """Shuffle the surprise series in blocks of 20 days and re-estimate; p is the share of draws at least as extreme,
    in the direction the prereg expects."""
    rng = np.random.default_rng(seed)
    n = len(s_win)
    starts = np.arange(0, n, PERM_BLOCK)
    keep = [np.isfinite(t["y"]) & np.isfinite(t["X"]).all(axis=1) for t in tests]
    exceed = np.zeros(len(tests))
    for _ in range(DRAWS):
        order = rng.permutation(len(starts))
        sp = np.concatenate([s_win[a:a + PERM_BLOCK] for a in starts[order]])
        lag = np.r_[0.0, sp[:-1]]
        for k, t in enumerate(tests):
            X = t["X"].copy()
            X[:, 1], X[:, 2] = sp, lag
            b = np.linalg.lstsq(X[keep[k]], t["y"][keep[k]], rcond=None)[0][1]
            sign = SIGN[t["outcome"]]
            exceed[k] += abs(b) >= abs(beta_obs[k]) if sign == 0 else sign * b >= sign * beta_obs[k]
    return (1 + exceed) / (DRAWS + 1)


def sup_wald(t):
    """Largest HAC Wald statistic for a shift in the surprise slope, over break dates in the middle 70%."""
    X, y = t["X"], t["y"]
    n = len(y)
    best, at = 0.0, None
    for tau in range(int(TRIM * n), int((1 - TRIM) * n)):
        post = np.zeros(n)
        post[tau:] = 1.0
        r = hc.ols_hac(np.column_stack([X, X[:, 1] * post]), y, t["lags"])
        w = (r["beta"][-1] / r["se_hac"][-1]) ** 2
        if w > best:
            best, at = w, tau
    return best, at


def run(aoi, start, end, tag, drop_roll=False, variant="", wti=False):
    from scipy import stats
    p = pd.read_parquet(INTERIM / "panel_daily.parquet")
    if wti:
        p = wti_panel(p)
    s, has_image = surprise(aoi, p.index, variant)
    tests = designs(p, s, start, end, drop_roll)
    rows = []
    for t in tests:
        r = hc.ols_hac(t["X"], t["y"], t["lags"])
        la = hc.ols_hac(t["X_la"], t["y"], 0)  # 0 lags is the plain White (EHW) error
        sign, t_la = SIGN[t["outcome"]], la["beta"][1] / la["se_hac"][1]
        rows.append({"outcome": t["outcome"], "h": t["h"], "sign": sign, "beta": r["beta"][1],
                     "se_hac": r["se_hac"][1], "t": r["beta"][1] / r["se_hac"][1], "n": r["n"], "r2": r["r2"],
                     "beta_la": la["beta"][1], "se_ehw_la": la["se_hac"][1],
                     "p_la": float(2 * stats.norm.sf(abs(t_la)) if sign == 0 else stats.norm.cdf(t_la))})
    res = pd.DataFrame(rows)
    tb = hc.bootstrap_tstats([t["X"] for t in tests], [t["y"] for t in tests], [1] * len(tests),
                             [t["lags"] for t in tests], DRAWS, BLOCK, SEED)
    # Statistics point the way the prereg expects. NaN draws, from resamples that can't be fitted, count as beating
    # the observed value.
    obs = np.array([directed(res.t[k], res.sign[k]) for k in range(len(res))])
    boot = np.column_stack([directed(tb[:, k], res.sign[k]) for k in range(len(res))])
    res["p_boot"] = [(1 + (~(boot[:, k] < obs[k])).sum()) / (DRAWS + 1) for k in range(len(res))]
    res["p_romano_wolf"] = hc.romano_wolf(obs, boot)
    res["p_block_perm"] = permutation_p(tests, tests[0]["X"][:, 1], res.beta.to_numpy())
    if tag == "calibration":
        sw = [sup_wald(t) for t in tests]
        res["sup_wald"] = [w for w, _ in sw]
        idx = p.index[(p.index >= pd.Timestamp(start)) & (p.index <= pd.Timestamp(end))]
        if drop_roll:
            idx = idx[~p.roll.loc[idx].to_numpy()]
        res["break_date"] = [idx[a].date() if a is not None else None for _, a in sw]
        res["break_5pct"] = res.sup_wald > SUPW_CRIT[0.05]
    res.insert(0, "box", aoi)
    if wti:
        res["outcome"] = res.outcome.replace("dfl", "wti_c1c4")
    tag = tag + ("_noroll" if drop_roll else "") + ("_wticheck" if wti else "")
    res.to_csv(RESULTS / f"h3_{tag}_{aoi}{variant}.csv", index=False)
    meta = {"box": aoi, "variant": variant, "sample": [start, end],
            "surprise_days": int(has_image[(p.index >= start) & (p.index <= end)].sum()),
            "draws": DRAWS, "block": BLOCK, "seed": SEED, "survivors_5pct": int((res.p_romano_wolf < 0.05).sum())}
    print(json.dumps(meta))
    print(res.round(4).to_string(index=False))
    return res, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["calibration", "holdout"])
    ap.add_argument("--box", default="gate", help="gate is the test, malacca is the placebo")
    ap.add_argument("--drop-roll", action="store_true", help="robustness run from amendment A1")
    ap.add_argument("--variant", choices=["", "ai2", "s1a"], default="", help="detector swap or S1A-only counts")
    ap.add_argument("--reopen", help="reason for opening the holdout a second time")
    ap.add_argument("--wti-check", action="store_true", help="amendment A1: WTI C1-C4 in place of dfl, to 5 Apr 2024")
    a = ap.parse_args()
    v = f"_{a.variant}" if a.variant else ""
    start, end = (CALIBRATION if a.sample == "calibration" else HOLDOUT)
    if a.wti_check:
        assert a.sample == "calibration", "the WTI curve ends in 2024"
        end = WTI_END
    if a.sample == "holdout":
        open_holdout(f"h3_{a.box}{v}" + ("_noroll" if a.drop_roll else ""), a.reopen)
    run(a.box, start, end, a.sample, a.drop_roll, v, a.wti_check)
    return 0


if __name__ == "__main__":
    sys.exit(main())
