"""H2 asks whether more of the radar ships in the gate went dark in 2026 than in calibration. Global Fishing Watch has
matched every Sentinel-1 detection against AIS, and a detection without a match is what I call dark here.

GFW only splits radar ships into fishing and non-fishing, with no tanker label, so I count every detection in the box.

See A3 in the prereg for why there is a second test against Malacca.
"""
import argparse
import io
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from config import AOIS, CALIBRATION, CUTOFF, HOLDOUT, RAW, RESULTS, ROOT, open_holdout

API = "https://gateway.api.globalfishingwatch.org/v3/4wings/report"
DATASET = "public-global-sar-presence:latest"
OUT = RAW / "gfw"
DRAWS, BLOCK, SEED = 2000, 20, 20261216
CONTROL = "malacca"


def token():
    raw = (ROOT / "keys" / "gfw.txt").read_text(encoding="utf-8").strip()
    tok = re.sub(r"^(GFW_TOKEN\s*=\s*)+", "", raw).strip().strip('"')
    if not tok:
        raise SystemExit("keys/gfw.txt is empty. Save it with one line, GFW_TOKEN=<token>.")
    return tok


def report(tok, aoi, start, end, matched):
    """GFW runs one report per user at a time and gives up after 100 s, so I ask for one year and one match flag per
    call and wait out a 429."""
    x0, y0, x1, y1 = AOIS[aoi]
    box = [[[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]]
    geo = {"type": "FeatureCollection",
           "features": [{"type": "Feature", "properties": {}, "geometry": {"type": "Polygon", "coordinates": box}}]}
    q = urllib.parse.urlencode({"datasets[0]": DATASET, "date-range": f"{start},{end}", "format": "JSON",
                                "temporal-resolution": "DAILY", "spatial-aggregation": "true",
                                "filters[0]": f"matched='{matched}'"})
    req = urllib.request.Request(f"{API}?{q}", data=json.dumps({"geojson": geo}).encode(), method="POST",
                                 headers={"Authorization": f"Bearer {tok}", "Content-Type": "application/json",
                                          "User-Agent": "hormuz-tanker-flows/1.0"})  # Cloudflare blocks urllib's own
    for wait in (0, 30, 60, 120, 240):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                body = r.read()
            break
        except urllib.error.HTTPError as e:
            if e.code not in (429, 503, 524):
                raise SystemExit(f"GFW said {e.code}: {e.read()[:300].decode(errors='replace')}")
    else:
        raise SystemExit("GFW kept refusing, try again later")
    if body[:2] == b"PK":  # the docs say reports can come zipped with a caveats file
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            body = z.read(next(n for n in z.namelist() if n.endswith(".json")))
    rows = [row for entry in json.loads(body)["entries"] for rows in entry.values() for row in rows]
    return pd.DataFrame(rows)


def daily(tok, aoi, years):
    OUT.mkdir(parents=True, exist_ok=True)
    out = {}
    for y in years:
        end = min(pd.Timestamp(f"{y + 1}-01-01"), pd.Timestamp(CUTOFF) + pd.Timedelta(days=1))
        for m in ("true", "false"):
            f = OUT / f"{aoi}_{y}_{m}.csv"
            if not f.exists():
                report(tok, aoi, f"{y}-01-01", end.date().isoformat(), m).to_csv(f, index=False)
            d = pd.read_csv(f)
            s = d.groupby(pd.to_datetime(d.date).dt.normalize())["detections"].sum() if len(d) else pd.Series(dtype=float)
            out[m] = pd.concat([out.get(m, pd.Series(dtype=float)), s])
    df = pd.DataFrame(out).fillna(0.0).rename(columns={"true": "matched", "false": "dark"}).sort_index()
    df = df[df.sum(axis=1) > 0]
    return df.assign(share=df.dark / (df.dark + df.matched))


def block_mean(x, rng):
    b = min(BLOCK, len(x))
    starts = rng.integers(0, len(x) - b + 1, size=-(-len(x) // b))
    return np.concatenate([x[s:s + b] for s in starts])[:len(x)].mean()


def test(cal, hold, seed=SEED):
    """I resample both samples in moving blocks of 20 image days and take mean(2026) minus mean(calibration) each
    time. Shifting those draws back by the observed gap gives the null of no change, and p is how often that null gap
    reaches the observed one."""
    rng = np.random.default_rng(seed)
    d = hold.mean() - cal.mean()
    draws = np.array([block_mean(hold, rng) - block_mean(cal, rng) for _ in range(DRAWS)])
    return d, float(np.mean(draws - d >= d))


def did(g0, g1, m0, m1, seed=SEED):
    """Same resampling as test(), on the gate's change from g0 to g1 minus Malacca's. The boxes are imaged on
    different days, hence year means."""
    rng = np.random.default_rng(seed)
    gap = lambda f: (f(g1) - f(g0)) - (f(m1) - f(m0))
    d = gap(np.mean)
    draws = np.array([gap(lambda x: block_mean(x, rng)) for _ in range(DRAWS)])
    return d, float(np.mean(draws - d >= d))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("sample", choices=["calibration", "holdout"])
    ap.add_argument("--aoi", default="gate")
    ap.add_argument("--reopen", help="reason for opening the holdout a second time")
    a = ap.parse_args()
    tok = token()
    y0, y1 = int(CALIBRATION[0][:4]), int(CALIBRATION[1][:4])
    cal = daily(tok, a.aoi, range(y0, y1 + 1))
    res = {"aoi": a.aoi, "dataset": DATASET, "cal_days": len(cal), "cal_share": float(cal.share.mean()),
           "cal_share_by_year": cal.share.groupby(cal.index.year).mean().round(4).to_dict()}
    yr = lambda df, y: df.share[df.index.year == y].to_numpy()
    if a.aoi != CONTROL:
        ctl = daily(tok, CONTROL, range(y0, y1 + 1))
        d, p = did(yr(cal, y1 - 1), yr(cal, y1), yr(ctl, y1 - 1), yr(ctl, y1))
        res["a3_check"] = {"years": [y1 - 1, y1], "diff": float(d), "p_one_sided": p}
    if a.sample == "holdout":
        res["commit"] = open_holdout(f"h2_{a.aoi}", a.reopen)
        hold = daily(tok, a.aoi, [int(HOLDOUT[0][:4])])
        hold = hold[hold.index <= pd.Timestamp(CUTOFF)]
        diff, p = test(cal.share.to_numpy(), hold.share.to_numpy())
        res |= {"hold_days": len(hold), "hold_share": float(hold.share.mean()), "diff": float(diff), "p_one_sided": p,
                "draws": DRAWS, "block": BLOCK, "seed": SEED}
        if a.aoi != CONTROL:
            ctl_hold = daily(tok, CONTROL, [int(HOLDOUT[0][:4])])
            ctl_hold = ctl_hold[ctl_hold.index <= pd.Timestamp(CUTOFF)]
            d, p = did(yr(cal, y1), hold.share.to_numpy(), yr(ctl, y1), ctl_hold.share.to_numpy())
            res["a3"] = {"years": [y1, y1 + 1], "control": CONTROL, "diff": float(d), "p_one_sided": p}
    (RESULTS / f"h2_{a.sample}_{a.aoi}.json").write_text(json.dumps(res, indent=2, default=str))
    print(json.dumps(res, indent=2, default=str))
    return 0


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        rng = np.random.default_rng(1)
        same = test(rng.normal(0.3, 0.05, 600), rng.normal(0.3, 0.05, 200))[1]
        up = test(rng.normal(0.3, 0.05, 600), rng.normal(0.4, 0.05, 200))[1]
        assert same > 0.05 and up < 0.01, (same, up)
        g0, m0 = rng.normal(0.3, 0.05, 100), rng.normal(0.3, 0.05, 100)
        drift = did(g0, rng.normal(0.2, 0.05, 100), m0, rng.normal(0.2, 0.05, 100))[1]
        gate_up = did(g0, rng.normal(0.4, 0.05, 100), m0, rng.normal(0.3, 0.05, 100))[1]
        assert drift > 0.05 and gate_up < 0.01, (drift, gate_up)
        print("selftest ok", round(same, 3), up, round(drift, 3), gate_up)
        sys.exit(0)
    sys.exit(main())
