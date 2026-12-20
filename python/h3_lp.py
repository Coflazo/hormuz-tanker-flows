"""H3: local projections of five price outcomes on the standardised flow surprise, with Romano-Wolf over all 20 tests.

The surprise is known at the close of day t, so each outcome is measured from that close to the close h trading
days later. Controls and lags follow prereg/PREREGISTRATION.md with amendment A1. `calibration` runs on 2019-2025
with every price after 2025 masked, `holdout` runs once on 2026 and is logged with its commit.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys

import numpy as np
import pandas as pd

import hormuz_core as hc
from config import CALIBRATION, HOLDOUT, INTERIM, RESULTS

HORIZONS = [1, 5, 10, 20]
DRAWS, BLOCK, SEED = 2000, 20.0, 20261216
PERM_BLOCK = 20
TRIM, STEP = 0.15, 5
# Andrews (1993) sup-Wald critical values for one tested coefficient with 15% trimming.
SUPW_CRIT = {0.10: 7.12, 0.05: 8.68, 0.01: 12.16}


def outcomes(p, drop_roll=False):
    """Each outcome as a running level, so the h-day response is a plain difference of two levels."""
    # Roll days are already missing or swapped in the panel, and a missing daily change adds nothing to the level.
    # The robustness run also leaves out the Dated Brent return the panel puts in on roll days.
    brent = p.brent_ret.mask(p.roll) if drop_roll else p.brent_ret
    return pd.DataFrame({
        "brent": brent.fillna(0).cumsum(),
        "dfl": p.dfl_chg.fillna(0).cumsum(),
        "ovx": p.ovx.ffill(),
        "crack": p.crack_chg.fillna(0).cumsum(),
        "tankers": p.tanker_ret.fillna(0).cumsum(),
    }, index=p.index)


def surprise(aoi, idx):
    f = pd.read_parquet(INTERIM / f"flow_{aoi}.parquet")
    f = f[f.surprise.notna()]
    # An image that becomes usable on an exchange holiday counts on the next trading day.
    pos = idx.searchsorted(f.available.values)
    f = f[pos < len(idx)].assign(t=idx[pos[pos < len(idx)]])
    s = f.groupby("t").surprise.mean()
    return s.reindex(idx).fillna(0.0), s.reindex(idx).notna()


def designs(p, s, start, end, drop_roll=False):
    """One (X, y) pair per outcome and horizon, all on the same daily axis so the bootstrap can share draws."""
    Y = outcomes(p, drop_roll)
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
        for h in HORIZONS:
            y = Y[name].shift(-h) - Y[name]
            out.append({"outcome": name, "h": h, "X": X[rows].to_numpy(float), "y": y[rows].to_numpy(float),
                        "lags": h + 5, "cols": list(X.columns)})
    return out


def permutation_p(tests, s_win, beta_obs, seed=SEED):
    """Shuffle the surprise series in blocks of 20 days and re-estimate; p is the share of |beta| at least as big."""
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
            exceed[k] += abs(b) >= abs(beta_obs[k])
    return (1 + exceed) / (DRAWS + 1)


def sup_wald(t):
    """Largest HAC Wald statistic for a shift in the surprise slope, over break dates in the middle 70%."""
    X, y = t["X"], t["y"]
    n = len(y)
    best, at = 0.0, None
    for tau in range(int(TRIM * n), int((1 - TRIM) * n), STEP):
        post = np.zeros(n)
        post[tau:] = 1.0
        r = hc.ols_hac(np.column_stack([X, X[:, 1] * post]), y, t["lags"])
        w = (r["beta"][-1] / r["se_hac"][-1]) ** 2
        if w > best:
            best, at = w, tau
    return best, at


def run(aoi, start, end, tag, drop_roll=False):
    p = pd.read_parquet(INTERIM / "panel_daily.parquet")
    s, has_image = surprise(aoi, p.index)
    tests = designs(p, s, start, end, drop_roll)
    rows = []
    for t in tests:
        r = hc.ols_hac(t["X"], t["y"], t["lags"])
        rows.append({"outcome": t["outcome"], "h": t["h"], "beta": r["beta"][1], "se_hac": r["se_hac"][1],
                     "t": r["beta"][1] / r["se_hac"][1], "n": r["n"], "r2": r["r2"]})
    res = pd.DataFrame(rows)
    tb = hc.bootstrap_tstats([t["X"] for t in tests], [t["y"] for t in tests], [1] * len(tests),
                             [t["lags"] for t in tests], DRAWS, BLOCK, SEED)
    res["p_boot"] = [(1 + (np.abs(tb[:, k]) >= abs(res.t[k])).sum()) / (DRAWS + 1) for k in range(len(res))]
    res["p_romano_wolf"] = hc.romano_wolf(res.t.to_numpy(), tb)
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
    tag = tag + ("_noroll" if drop_roll else "")
    res.to_csv(RESULTS / f"h3_{tag}_{aoi}.csv", index=False)
    meta = {"box": aoi, "sample": [start, end], "surprise_days": int(has_image[(p.index >= start) & (p.index <= end)].sum()),
            "draws": DRAWS, "block": BLOCK, "seed": SEED, "survivors_5pct": int((res.p_romano_wolf < 0.05).sum())}
    print(json.dumps(meta))
    print(res.round(4).to_string(index=False))
    return res, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["calibration", "holdout"])
    ap.add_argument("--box", default="gate", help="gate is the test, malacca is the placebo")
    ap.add_argument("--drop-roll", action="store_true", help="robustness run from amendment A1")
    a = ap.parse_args()
    start, end = (CALIBRATION if a.sample == "calibration" else HOLDOUT)
    if a.sample == "holdout":
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        with open(RESULTS / "holdout_log.csv", "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')},h3_{a.box},{head}\n")
    run(a.box, start, end, a.sample, a.drop_roll)
    return 0


if __name__ == "__main__":
    sys.exit(main())
