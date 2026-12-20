"""Runs the C++ CFAR over every Sentinel-1 RTC scene of each box and appends what it finds to data/interim/s1.

Each scene is read at 20 m from its overview onto one fixed UTM grid per box, so the land mask and static targets
line up across scenes.
"""
import argparse
import csv
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import pandas as pd
import planetary_computer as pc
import rasterio
from affine import Affine
from pyproj import Transformer
from pystac_client import Client
from rasterio.transform import from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window, WindowError, from_bounds
from scipy.ndimage import binary_erosion

import hormuz_core as hc
from config import AOIS, INTERIM

PX = 20.0
UTM = {"gate": 32640, "fujairah": 32640, "yanbu": 32637, "ras_tanura": 32639, "kharg": 32639, "malacca": 32647}
OUT = INTERIM / "s1"
STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
GDAL = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="2",
            GDAL_HTTP_MERGE_CONSECUTIVE_RANGES="YES")
SCENE_COLS = ["aoi", "scene_id", "datetime", "platform", "orbit_state", "relative_orbit", "status", "n_det",
              "exposure", "seconds"]
DET_COLS = ["aoi", "scene_id", "datetime", "row", "col", "lon", "lat", "pixels", "length_m", "width_m",
            "orientation_rad", "peak_db", "mean_db", "vh_peak_db"]


def grid(aoi):
    crs = f"EPSG:{UTM[aoi]}"
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", crs, *AOIS[aoi])
    x0, y1 = np.floor(x0 / PX) * PX, np.ceil(y1 / PX) * PX
    shape = (int(np.ceil((y1 - y0) / PX)), int(np.ceil((x1 - x0) / PX)))
    return crs, from_origin(x0, y1, PX, PX), shape


def water_mask(cat, aoi):
    path = OUT / f"water_{aoi}.npy"
    if path.exists():
        return np.load(path)
    crs, tr, shape = grid(aoi)
    cls = np.zeros(shape, np.uint8)  # WorldCover has no tiles over open sea, and 0 is also its nodata
    for it in cat.search(collections=["esa-worldcover"], bbox=AOIS[aoi]).items():
        if "2021" not in it.id:
            continue
        with rasterio.open(pc.sign(it).assets["map"].href) as src:
            reproject(rasterio.band(src, 1), cls, dst_transform=tr, dst_crs=crs, resampling=Resampling.mode,
                      src_nodata=0, dst_nodata=0, init_dest_nodata=False)
    # Class 80 is open water. Pulling the coast back 40 m keeps piers and breakwaters out of the detector.
    water = binary_erosion((cls == 80) | (cls == 0), iterations=2, border_value=1)
    np.save(path, water)
    return water


def read_band(href, crs, tr, shape):
    """One band on the box grid in linear power, NaN where there is no data."""
    x0, y1 = tr.c, tr.f
    bounds = (x0, y1 - shape[0] * PX, x0 + shape[1] * PX, y1)
    with rasterio.open(href) as src:
        w = from_bounds(*transform_bounds(crs, src.crs, *bounds), src.transform).round_offsets().round_lengths()
        w = w.intersection(Window(0, 0, src.width, src.height))
        oh, ow = max(1, int(w.height) // 2), max(1, int(w.width) // 2)  # half resolution comes off the overview
        a = src.read(1, window=w, out_shape=(oh, ow)).astype(np.float32)
        a[(a == src.nodata) | ~(a > 0)] = np.nan
        st = src.window_transform(w) * Affine.scale(w.width / ow, w.height / oh)
        dst = np.full(shape, np.nan, np.float32)
        reproject(a, dst, src_transform=st, src_crs=src.crs, dst_transform=tr, dst_crs=crs,
                  resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
    return dst


def run_scene(item, aoi, water):
    crs, tr, shape = grid(aoi)
    item = pc.sign(item)
    with rasterio.Env(**GDAL):
        vv = read_band(item.assets["vv"].href, crs, tr, shape)
        vh = read_band(item.assets["vh"].href, crs, tr, shape) if "vh" in item.assets else None
    with np.errstate(divide="ignore", invalid="ignore"):
        vv = 10 * np.log10(vv)
        valid = np.isfinite(vv) & water
        exposure = valid.sum() / max(1, water.sum())
        d = hc.cfar_detect(np.ascontiguousarray(vv), valid.astype(np.uint8))
        n = len(d["row"])
        vh_peak = np.full(n, np.nan)
        if vh is not None and n:
            vh = 10 * np.log10(vh)
            r = np.clip(np.round(d["row"]).astype(int), 1, shape[0] - 2)
            c = np.clip(np.round(d["col"]).astype(int), 1, shape[1] - 2)
            # Ships stay bright in VH, most clutter doesn't.
            vh_peak = np.fmax.reduce([vh[r + i, c + j] for i in (-1, 0, 1) for j in (-1, 0, 1)])
    x = tr.c + (d["col"] + 0.5) * tr.a
    y = tr.f + (d["row"] + 0.5) * tr.e
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(x, y)
    dets = pd.DataFrame({"row": d["row"], "col": d["col"], "lon": lon, "lat": lat, "pixels": d["pixels"],
                         "length_m": d["length_m"], "width_m": d["width_m"], "orientation_rad": d["orientation_rad"],
                         "peak_db": d["peak_db"], "mean_db": d["mean_db"], "vh_peak_db": vh_peak})
    return dets, float(exposure)


def attempt(item, aoi, water, tries=3):
    start = time.time()
    for k in range(tries):
        try:
            return run_scene(item, aoi, water), "ok", time.time() - start
        except WindowError:
            return (pd.DataFrame(), 0.0), "no_overlap", time.time() - start
        except Exception as exc:  # network blips are common over 5,000 reads, so only the third failure gets logged
            if k == tries - 1:
                return (pd.DataFrame(), 0.0), f"error: {type(exc).__name__}: {str(exc)[:120]}", time.time() - start
            time.sleep(5 * (k + 1))


def appender(path, cols):
    new = not path.exists()
    f = open(path, "a", newline="", encoding="utf-8")
    w = csv.DictWriter(f, fieldnames=cols)
    if new:
        w.writeheader()
    return f, w


def repair():
    """Detections are written before their scene row. After a kill, orphan detections go and any ok scene with the
    wrong row count runs again."""
    s, d = OUT / "scenes.csv", OUT / "detections.csv"
    if not (s.exists() and d.exists()):
        return
    log, det = pd.read_csv(s), pd.read_csv(d, usecols=["aoi", "scene_id"])
    ok = log[log.status == "ok"].drop_duplicates(["aoi", "scene_id"], keep="last")
    got = det.groupby(["aoi", "scene_id"]).size()
    short = {k for k, n in zip(zip(ok.aoi, ok.scene_id), ok.n_det) if got.get(k, 0) != n}
    good = set(zip(ok.aoi, ok.scene_id)) - short
    keep = np.array([k in good for k in zip(det.aoi, det.scene_id)])
    if short or not keep.all():
        print(f"repair: {len(short)} short scenes rerun, {int((~keep).sum())} orphan rows dropped", flush=True)
        pd.read_csv(d)[keep].to_csv(d, index=False)
        log[[k not in short for k in zip(log.aoi, log.scene_id)]].to_csv(s, index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi", nargs="*", default=list(AOIS))
    ap.add_argument("--limit", type=int, default=0, help="scenes per box, 0 for all")
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--min-coverage", type=float, default=0.2)
    args = ap.parse_args()

    OUT.mkdir(parents=True, exist_ok=True)
    repair()
    idx = pd.read_parquet(INTERIM / "stac_index.parquet")
    idx = idx[(idx.collection == "sentinel-1-rtc") & (idx.aoi_coverage >= args.min_coverage) & idx.aoi.isin(args.aoi)]
    done = set()
    if (OUT / "scenes.csv").exists():
        log = pd.read_csv(OUT / "scenes.csv")
        done = set(map(tuple, log.loc[log.status.isin(["ok", "no_overlap"]), ["aoi", "scene_id"]].values))
    idx = idx[[(a, s) not in done for a, s in zip(idx.aoi, idx.id)]].sort_values(["aoi", "datetime"])
    if args.limit:
        idx = idx.groupby("aoi").head(args.limit)
    print(f"{len(idx)} box-scene pairs to run", flush=True)
    if idx.empty:
        return 0

    cat = Client.open(STAC)
    items = {}
    ids = idx.id.unique().tolist()
    for i in range(0, len(ids), 100):
        items.update({it.id: it for it in cat.search(collections=["sentinel-1-rtc"], ids=ids[i:i + 100]).items()})
    masks = {a: water_mask(cat, a) for a in idx.aoi.unique()}

    sf, sw = appender(OUT / "scenes.csv", SCENE_COLS)
    df, dw = appender(OUT / "detections.csv", DET_COLS)
    t0, n_done = time.time(), 0
    with ThreadPoolExecutor(args.workers) as pool:
        futs = {}
        for r in idx.itertuples():
            if r.id in items:
                futs[pool.submit(attempt, items[r.id], r.aoi, masks[r.aoi])] = r
        for fut in as_completed(futs):
            r = futs[fut]
            (dets, exposure), status, secs = fut.result()
            for d in dets.to_dict("records"):
                dw.writerow({"aoi": r.aoi, "scene_id": r.id, "datetime": r.datetime.isoformat(), **d})
            df.flush()
            # Planetary Computer went lower case in mid 2025
            sw.writerow({"aoi": r.aoi, "scene_id": r.id, "datetime": r.datetime.isoformat(),
                         "platform": str(r.platform).upper(), "orbit_state": r.orbit_state,
                         "relative_orbit": r.relative_orbit, "status": status, "n_det": len(dets),
                         "exposure": round(exposure, 4), "seconds": round(secs, 1)})
            sf.flush()
            n_done += 1
            if n_done % 25 == 0 or n_done == len(futs):
                rate = n_done / (time.time() - t0)
                print(f"{n_done}/{len(futs)} scenes, {rate * 3600:.0f}/h, last {r.aoi} {r.datetime:%Y-%m-%d} "
                      f"{status} {len(dets)} det", flush=True)
    sf.close(); df.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
