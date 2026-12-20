"""I count tankers per box and per day from the raw CFAR detections here, and build the state-space flow index from
those counts (stage S6 of the plan).

Anything I could tune was fitted on calibration rows only: the static-target cells, the minimum tanker length and the
two variances. All of it sits in results/s6_spec.json and the holdout reuses it as is.
"""
import argparse
import json
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

import hormuz_core as hc
from config import AOIS, CALIBRATION, CUTOFF, INTERIM, RESULTS

# The AI2 swap reads the same way from its own folder. Its pixels are 9.55 m, so a 100 m cell is 10 of them.
DETECTORS = {"cfar": (INTERIM / "s1", 5, ""), "ai2": (INTERIM / "ai2", 10, "_ai2")}
CELL_PX = 5
STATIC_SHARE = 0.3     # a cell lit in 30% of calibration scenes is a platform, buoy or pier, not traffic
LENGTHS = [80, 100, 120, 150, 180, 200, 230]
CAL_END = pd.Timestamp(CALIBRATION[1], tz="UTC") + pd.Timedelta(days=1)


def load(folder):
    scenes = pd.read_csv(folder / "scenes.csv", parse_dates=["datetime"])
    scenes = scenes[scenes.status == "ok"].drop_duplicates(["aoi", "scene_id"], keep="last")
    det = pd.read_csv(folder / "detections.csv", parse_dates=["datetime"])
    # A run stopped between the two writes leaves a scene logged ok with only part of its detections.
    got = det.groupby(["aoi", "scene_id"]).size().rename("rows")
    scenes = scenes.join(got, on=["aoi", "scene_id"]).fillna({"rows": 0})
    bad = scenes[scenes.rows != scenes.n_det]
    if len(bad):
        print(f"dropping {len(bad)} scenes whose detections were cut short", file=sys.stderr)
    scenes = scenes[scenes.rows == scenes.n_det].drop(columns="rows")
    det = det.merge(scenes[["aoi", "scene_id"]], on=["aoi", "scene_id"])
    return scenes, det


def static_cells(scenes, det, aoi):
    cal = scenes[(scenes.aoi == aoi) & (scenes.datetime < CAL_END) & (scenes.exposure > 0.5)]
    d = det[det.scene_id.isin(cal.scene_id) & (det.aoi == aoi)]
    cells = pd.DataFrame({"r": (d.row // CELL_PX).astype(int), "c": (d.col // CELL_PX).astype(int), "s": d.scene_id})
    share = cells.drop_duplicates().groupby(["r", "c"]).size() / max(1, len(cal))
    hot = set(share[share > STATIC_SHARE].index)
    # Positions jitter by a pixel or two between passes, so the neighbouring cells go too.
    return {(r + i, c + j) for r, c in hot for i in (-1, 0, 1) for j in (-1, 0, 1)}


def clean(scenes, det, aoi):
    d = det[det.aoi == aoi]
    x0, y0, x1, y1 = AOIS[aoi]
    d = d[d.lon.between(x0, x1) & d.lat.between(y0, y1)]
    static = static_cells(scenes, det, aoi)
    keep = [(r, c) not in static for r, c in zip((d.row // CELL_PX).astype(int), (d.col // CELL_PX).astype(int))]
    return d[keep], len(static)


def daily_counts(scenes, d, aoi, min_len):
    s = scenes[scenes.aoi == aoi].set_index("scene_id")
    if "length_m" in d:
        d = d[d.length_m >= min_len]
    n = d.groupby("scene_id").size().reindex(s.index, fill_value=0)
    s = s.assign(y=n)
    s["day"] = s.datetime.dt.tz_convert("UTC").dt.normalize().dt.tz_localize(None)
    # When two passes land on one day I add both the counts and the exposures, which is fine for Poisson counts with one rate.
    day = s.groupby("day").agg(y=("y", "sum"), exposure=("exposure", "sum"), acquired=("datetime", "max"))
    return day[day.exposure > 0.2]


def first_close_after(ts):
    """Returns the first ICE Brent close (19:30 London) that comes strictly after the image time plus 24 h."""
    t = ts + pd.Timedelta(hours=24)
    for k in range(10):
        day = (t.tz_convert("Europe/London").normalize() + pd.Timedelta(days=k))
        close = day + pd.Timedelta(hours=19, minutes=30)
        if close.weekday() < 5 and close > t:
            return close.tz_localize(None).normalize()
    raise ValueError(ts)


def pick_length(scenes, det):
    pw = pd.read_parquet(INTERIM / "portwatch.parquet")
    pw = pw[pw.portname == "Strait of Hormuz"].set_index("date")["n_tanker"]
    d, _ = clean(scenes, det, "gate")
    rows = []
    for L in LENGTHS:
        day = daily_counts(scenes, d, "gate", L)
        day = day[day.index < CAL_END.tz_localize(None)].join(pw, how="inner")
        rate = day.y / day.exposure
        rows.append({"min_len": L, "n_days": len(day), "spearman": rate.corr(day.n_tanker, method="spearman")})
    tab = pd.DataFrame(rows)
    return int(tab.loc[tab.spearman.idxmax(), "min_len"]), tab


def local_level(z, fit_end):
    """The model is a local level on the log rate, and its state moves one step per calendar day, so after a long gap
    between images the prediction is wider. Both variances are maximum likelihood fits on calibration days, and then
    the filter runs over the whole series."""
    one = np.eye(1)
    cal = z.reindex(pd.date_range(z.index.min(), z.index.max(), freq="D"))
    y = cal.to_numpy().reshape(-1, 1)
    fit_rows = cal.index < fit_end

    def run(logq, logh, rows):
        return hc.kalman(one, np.zeros(1), np.exp(logq) * one, one, np.zeros(1), np.exp(logh) * one,
                         np.array([np.nanmean(y[:20])]), 10 * one, rows, False, 1)

    nll = lambda p: -run(p[0], p[1], y[fit_rows])["loglik"]
    opt = minimize(nll, x0=[np.log(0.01), np.log(0.1)], method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8})
    res = run(opt.x[0], opt.x[1], y)
    out = pd.DataFrame({"level": res["filtered"][:, 0], "innovation": res["innovation"][:, 0],
                        "innovation_var": res["innovation_var"][:, 0]}, index=cal.index).loc[z.index]
    return {"q": float(np.exp(opt.x[0])), "h": float(np.exp(opt.x[1])), "loglik": float(-opt.fun)}, out


def main():
    global CELL_PX
    ap = argparse.ArgumentParser()
    ap.add_argument("--detector", choices=list(DETECTORS), default="cfar")
    folder, CELL_PX, suffix = DETECTORS[ap.parse_args().detector]
    RESULTS.mkdir(exist_ok=True)
    scenes, det = load(folder)
    # AI2 gives no hull length, so only the CFAR counts get a length cut.
    min_len, tab = pick_length(scenes, det) if "length_m" in det else (0, None)
    if tab is not None:
        print(tab.round(3).to_string(index=False))
        tab.to_csv(RESULTS / "s6_length_grid.csv", index=False)
    spec = {"min_len_m": min_len, "cell_px": CELL_PX, "static_share": STATIC_SHARE, "boxes": {}}
    for aoi in AOIS:
        if not (scenes.aoi == aoi).any():
            continue
        d, n_static = clean(scenes, det, aoi)
        day = daily_counts(scenes, d, aoi, min_len)
        day = day[day.index <= pd.Timestamp(CUTOFF)]
        # Adding half a count before the log keeps the zero days, and once the strait closes there are many.
        day["z"] = np.log((day.y + 0.5) / day.exposure)
        fit_end = CAL_END.tz_localize(None)
        par, res = local_level(day.z, fit_end)
        day = day.join(res)
        day["surprise"] = day.innovation / np.sqrt(day.innovation_var)
        day["available"] = [first_close_after(t) for t in day.acquired]
        day.to_parquet(INTERIM / f"flow_{aoi}{suffix}.parquet")
        spec["boxes"][aoi] = {"static_cells": n_static, "days": int(len(day)), "cal_days": int((day.index < fit_end).sum()), **par}
        print(f"{aoi:11s} {len(day):5d} image days, {n_static:5d} static cells, q={par['q']:.4f} h={par['h']:.4f}")
    (RESULTS / f"s6_spec{suffix}.json").write_text(json.dumps(spec, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
