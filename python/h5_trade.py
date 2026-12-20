"""H5: the one trading rule fixed in the pre-registration, scored after costs and after counting every rule we tried.

Long Brent when the surprise is below -1, short above +1, hold 5 days, no stacking, 3 bp a side and a second
round trip whenever a held position crosses a roll. Every run appends to results/trials.csv, and the deflated
Sharpe (Bailey and Lopez de Prado 2014) counts each distinct rule in that file as a trial.
"""
import argparse
import datetime as dt
import json
import subprocess
import sys

import numpy as np
import pandas as pd
from scipy import stats

import hormuz_core as hc
from config import CALIBRATION, HOLDOUT, INTERIM, RESULTS
from h3_lp import surprise

RULE = dict(threshold=1.0, hold=5, direction=-1, cost_bps=3.0)
TRIALS = RESULTS / "trials.csv"


def deflated_sharpe(pnl, trial_srs):
    """Probability that the true per-day Sharpe beats the best one expected from len(trial_srs) tries of noise."""
    if pnl.std() == 0:
        return float("nan"), float("nan")  # the rule never traded
    sr = pnl.mean() / pnl.std(ddof=1)
    n, g3, g4 = len(pnl), stats.skew(pnl), stats.kurtosis(pnl, fisher=False)
    k = len(trial_srs)
    sr0 = 0.0
    if k > 1:
        e = np.euler_gamma
        sr0 = np.std(trial_srs, ddof=1) * ((1 - e) * stats.norm.ppf(1 - 1 / k) + e * stats.norm.ppf(1 - 1 / (k * np.e)))
    z = (sr - sr0) * np.sqrt(n - 1) / np.sqrt(1 - g3 * sr + (g4 - 1) / 4 * sr ** 2)
    return float(stats.norm.cdf(z)), float(sr0)


def run(aoi, lo, hi, tag):
    p = pd.read_parquet(INTERIM / "panel_daily.parquet")
    s, _ = surprise(aoi, p.index)
    win = (p.index >= pd.Timestamp(lo)) & (p.index <= pd.Timestamp(hi))
    # The position set at the close of t earns the move to the close of t+1.
    fwd = p.brent_ret.shift(-1)
    fwd[p.index >= pd.Timestamp(hi)] = np.nan
    sig, ret, roll = s[win].to_numpy(), fwd[win].fillna(0).to_numpy(), p.roll.shift(-1, fill_value=False)[win].to_numpy()
    bt = hc.backtest_threshold(sig, ret, RULE["threshold"], RULE["hold"], RULE["direction"], RULE["cost_bps"], 252)
    pos = bt["position"]
    pnl = bt["pnl"] - 2 * RULE["cost_bps"] * 1e-4 * np.abs(pos) * roll
    bh = ret
    rc_zero, spa_zero = hc.spa_test(pnl.reshape(-1, 1), 2000, 20.0, 7)
    rc_bh, spa_bh = hc.spa_test((pnl - bh).reshape(-1, 1), 2000, 20.0, 8)
    rule = json.dumps({**RULE, "box": aoi}, sort_keys=True)
    sr_day = float(pnl.mean() / pnl.std(ddof=1)) if pnl.std() > 0 else 0.0
    with open(TRIALS, "a", encoding="utf-8") as f:
        if f.tell() == 0:
            f.write("timestamp,sample,rule,sharpe_daily,n\n")
        f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')},{tag},\"{rule.replace(chr(34), chr(39))}\",{sr_day},{len(pnl)}\n")
    trials = pd.read_csv(TRIALS)
    per_rule = trials.groupby("rule").sharpe_daily.last().to_numpy()
    dsr, sr0 = deflated_sharpe(pnl, per_rule)
    eq = np.cumsum(pnl)
    out = {"box": aoi, "sample": [lo, hi], "rule": RULE, "days": int(len(pnl)), "trades": int(bt["trades"]),
           "days_in_market": int((pos != 0).sum()), "sharpe_annual": float(sr_day * np.sqrt(252)),
           "total_log_return": float(eq[-1]), "max_drawdown": float(np.max(np.maximum.accumulate(eq) - eq)),
           "buy_hold_sharpe_annual": float(bh.mean() / bh.std(ddof=1) * np.sqrt(252)),
           "deflated_sharpe_prob": dsr, "sr0_daily": sr0, "distinct_rules": int(len(per_rule)),
           "spa_vs_zero_p": spa_zero, "rc_vs_zero_p": rc_zero, "spa_vs_buy_hold_p": spa_bh, "rc_vs_buy_hold_p": rc_bh}
    print(json.dumps(out, indent=2))
    (RESULTS / f"h5_{tag}_{aoi}.json").write_text(json.dumps(out, indent=2))
    pd.DataFrame({"position": pos, "pnl": pnl, "equity": eq, "buy_hold": np.cumsum(bh)},
                 index=p.index[win]).to_csv(RESULTS / f"h5_{tag}_{aoi}_path.csv")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["calibration", "holdout"])
    ap.add_argument("--box", default="gate")
    a = ap.parse_args()
    lo, hi = CALIBRATION if a.sample == "calibration" else HOLDOUT
    if a.sample == "holdout":
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        with open(RESULTS / "holdout_log.csv", "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')},h5_{a.box},{head}\n")
    run(a.box, lo, hi, a.sample)
    return 0


if __name__ == "__main__":
    sys.exit(main())
