"""Here I test H1, whether the SAR count in the gate box tracks PortWatch and helps forecast the next week of transits.

There is one forecast per image day from an expanding window. The benchmark only has PortWatch up to day d. The
challenger gets the SAR log rate on day d on top. I score them with the out-of-sample R2 of Campbell and Thompson (2008)
and the Clark and West (2007) test.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy import stats

import hormuz_core as hc
from config import CALIBRATION, HOLDOUT, INTERIM, RESULTS, open_holdout

AHEAD, BACK = 7, 7
MIN_TRAIN = 60  # image days before the first forecast. At about 85 image days a year over the gate that is nine months


def frame(end, aoi="gate", port="Strait of Hormuz", variant=""):
    pw = pd.read_parquet(INTERIM / "portwatch.parquet")
    pw = pw[pw.portname == port].set_index("date").n_tanker.asfreq("D")
    pw = pw[pw.index <= pd.Timestamp(end)]  # targets near the end of a sample must not reach past it
    f = pd.read_parquet(INTERIM / f"flow_{aoi}{variant}.parquet")
    d = pd.DataFrame(index=f.index)
    d["sar"] = f.z
    d["sar_rate"] = f.y / f.exposure
    d["pw_today"] = pw.reindex(d.index)
    d["pw_back"] = pw.rolling(BACK).mean().reindex(d.index)
    # For the mean of days d+1 to d+7 I take the trailing 7-day mean and shift it back by AHEAD.
    d["target"] = pw.rolling(AHEAD).mean().shift(-AHEAD).reindex(d.index)
    return d.dropna()


def expanding(d, start):
    """Each row from start on gets a forecast from OLS on the rows whose target was already known that day."""
    rows = []
    for i in np.flatnonzero(d.index >= start):
        # A row's target reaches 7 days past its own day, so rows from the last week hold PortWatch days we can't know yet.
        tr, te = d[d.index <= d.index[i] - pd.Timedelta(days=AHEAD)], d.iloc[i]
        if len(tr) < MIN_TRAIN:
            continue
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
    # Targets of image days less than a week apart overlap, so the lags cover the most images seen in any week.
    lags = int(pd.Series(1.0, index=o.index).rolling(f"{AHEAD}D").sum().max())
    r = hc.ols_hac(np.ones((len(cw), 1)), cw.to_numpy(), lags)
    t = r["beta"][0] / r["se_hac"][0]
    return {"n": len(o), "oos_r2": float(r2), "cw_t": float(t), "cw_p_one_sided": float(1 - stats.norm.cdf(t)),
            "cw_hac_lags": lags}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["calibration", "holdout"])
    ap.add_argument("--box", default="gate")
    ap.add_argument("--variant", choices=["", "ai2", "s1a"], default="", help="detector swap or S1A-only counts")
    ap.add_argument("--reopen", help="reason for opening the holdout a second time")
    a = ap.parse_args()
    v = f"_{a.variant}" if a.variant else ""
    lo, hi = CALIBRATION if a.sample == "calibration" else HOLDOUT
    if a.sample == "holdout":
        open_holdout(f"h1_{a.box}{v}", a.reopen)
    d = frame(hi, a.box, variant=v)
    d = d[d.index <= pd.Timestamp(hi)]
    o = expanding(d, pd.Timestamp(lo))
    win = d[(d.index >= pd.Timestamp(lo))]
    out = {"box": a.box, "variant": a.variant, "sample": [lo, hi], **score(o),
           "spearman_matched": float(win.sar_rate.corr(win.pw_today, method="spearman")),
           "pearson_log_matched": float(win.sar.corr(np.log1p(win.pw_today)))}
    print(json.dumps(out, indent=2))
    (RESULTS / f"h1_{a.sample}_{a.box}{v}.json").write_text(json.dumps(out, indent=2))
    o.to_csv(RESULTS / f"h1_{a.sample}_{a.box}{v}_forecasts.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
