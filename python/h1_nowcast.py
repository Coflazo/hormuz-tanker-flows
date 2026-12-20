"""H1: does the SAR count in the gate box track PortWatch, and does it help forecast the next week of transits?

Expanding window, one forecast per image day. The benchmark uses PortWatch up to day d only; the challenger adds
the SAR log rate on day d. Out-of-sample R2 (Campbell and Thompson 2008) and the Clark and West (2007) test.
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

AHEAD, BACK = 7, 7
MIN_TRAIN = 60  # image days before the first forecast, about a year and a half at a 12-day revisit


def frame(end, aoi="gate", port="Strait of Hormuz"):
    pw = pd.read_parquet(INTERIM / "portwatch.parquet")
    pw = pw[pw.portname == port].set_index("date").n_tanker.asfreq("D")
    pw = pw[pw.index <= pd.Timestamp(end)]  # targets near the end of a sample must not reach past it
    f = pd.read_parquet(INTERIM / f"flow_{aoi}.parquet")
    d = pd.DataFrame(index=f.index)
    d["sar"] = f.z
    d["sar_rate"] = f.y / f.exposure
    d["pw_today"] = pw.reindex(d.index)
    d["pw_back"] = pw.rolling(BACK).mean().reindex(d.index)
    # Mean of days d+1..d+7: shift back by AHEAD, then take the trailing window.
    d["target"] = pw.rolling(AHEAD).mean().shift(-AHEAD).reindex(d.index)
    return d.dropna()


def expanding(d, start):
    """Forecast each row from start on with OLS fitted on all earlier rows."""
    rows = []
    for i in np.flatnonzero(d.index >= start):
        if i < MIN_TRAIN:
            continue
        tr, te = d.iloc[:i], d.iloc[i]
        xb = np.column_stack([np.ones(len(tr)), tr.pw_back])
        xa = np.column_stack([xb, tr.sar])
        bb = np.linalg.lstsq(xb, tr.target, rcond=None)[0]
        ba = np.linalg.lstsq(xa, tr.target, rcond=None)[0]
        fb = bb @ [1, te.pw_back]
        fa = ba @ [1, te.pw_back, te.sar]
        rows.append({"day": d.index[i], "y": te.target, "f_bench": fb, "f_sar": fa})
    return pd.DataFrame(rows).set_index("day")


def score(o):
    eb, ea = o.y - o.f_bench, o.y - o.f_sar
    r2 = 1 - (ea ** 2).sum() / (eb ** 2).sum()
    # Clark-West adds back the noise from estimating the extra slope, so nested models are compared fairly.
    cw = eb ** 2 - (ea ** 2 - (o.f_bench - o.f_sar) ** 2)
    r = hc.ols_hac(np.ones((len(cw), 1)), cw.to_numpy(), 4)
    t = r["beta"][0] / r["se_hac"][0]
    return {"n": len(o), "oos_r2": float(r2), "cw_t": float(t), "cw_p_one_sided": float(1 - stats.norm.cdf(t))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["calibration", "holdout"])
    ap.add_argument("--box", default="gate")
    a = ap.parse_args()
    lo, hi = CALIBRATION if a.sample == "calibration" else HOLDOUT
    d = frame(hi, a.box)
    if a.sample == "holdout":
        head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        with open(RESULTS / "holdout_log.csv", "a", encoding="utf-8") as f:
            f.write(f"{dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds')},h1_{a.box},{head}\n")
    d = d[d.index <= pd.Timestamp(hi)]
    o = expanding(d, pd.Timestamp(lo))
    win = d[(d.index >= pd.Timestamp(lo))]
    out = {"box": a.box, "sample": [lo, hi], **score(o),
           "spearman_matched": float(win.sar_rate.corr(win.pw_today, method="spearman")),
           "pearson_log_matched": float(win.sar.corr(np.log1p(win.pw_today)))}
    print(json.dumps(out, indent=2))
    (RESULTS / f"h1_{a.sample}_{a.box}.json").write_text(json.dumps(out, indent=2))
    o.to_csv(RESULTS / f"h1_{a.sample}_{a.box}_forecasts.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
