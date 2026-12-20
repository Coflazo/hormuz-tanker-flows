"""Second detector for the pre-registered swap: AI2's Sentinel-1 Faster R-CNN (allenai/vessel-detection-sentinels,
Apache-2.0) run on the GPU over the same scenes the CFAR run uses.

Their pipeline wants whole SAFE products from Copernicus. I feed it the same input from Planetary Computer instead:
the GRD amplitude for the box, warped onto Web Mercator at zoom 13 (9.55 m) with the scene's GCPs, clipped to 0..255
as uint8 in the order vh, vv. No past passes go in, and the model then puts zeros in its history branch, which their
code allows. Their defaults for the rest: 2048 px windows, 400 px padding, score 0.9, and NMS at 10 px.
"""
import argparse
import csv
import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
import torch
from pyproj import Transformer
from rasterio.control import GroundControlPoint
from rasterio.transform import GCPTransformer, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window

import detect_s1 as ds
from config import AOIS, INTERIM, ROOT

EXT = ROOT / "external"
OUT = INTERIM / "ai2"
PX = 40075016.685578488 / 512 / 2 ** 13
WIN, PAD, OVERLAP, CONF, NMS_PX = 2048, 400, 20, 0.9, 10


def load_model(device):
    # Their models/__init__.py pulls in the training stack, so the package is registered by hand and only
    # frcnn_cmp2 and the frcnn module it needs get imported.
    spec = importlib.machinery.ModuleSpec("ai2models", None, is_package=True)
    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(EXT / "vessel-detection-sentinels" / "src" / "models")]
    sys.modules["ai2models"] = pkg
    from ai2models.frcnn_cmp2 import FasterRCNNModel
    cfg = json.loads((EXT / "vessel-detection-sentinels" / "data" / "model_artifacts" / "sentinel-1" / "frcnn_cmp2" /
                      "3dff445" / "cfg.json").read_text())
    model = FasterRCNNModel({"Options": cfg["Options"], "Data": cfg["Data"], "Example": [torch.zeros(2, WIN, WIN), None]})
    state = torch.load(EXT / "weights" / "s1_frcnn_cmp2_3dff445.pth", map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def grid(aoi):
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:3857", *AOIS[aoi])
    x0, y1 = np.floor(x0 / PX) * PX, np.ceil(y1 / PX) * PX
    return from_origin(x0, y1, PX, PX), (int(np.ceil((y1 - y0) / PX)), int(np.ceil((x1 - x0) / PX)))


def read_grd(href, aoi, tr, shape):
    with rasterio.open(href) as src:
        gcps, gcrs = src.gcps
        lon0, lat0, lon1, lat1 = AOIS[aoi]
        lons, lats = [lon0, lon1, lon0, lon1], [lat0, lat0, lat1, lat1]
        rows, cols = GCPTransformer(gcps).rowcol(lons, lats)
        r0, c0 = max(0, min(rows) - 64), max(0, min(cols) - 64)
        r1, c1 = min(src.height, max(rows) + 64), min(src.width, max(cols) + 64)
        if r1 <= r0 or c1 <= c0:
            raise ValueError("box outside scene")
        a = src.read(1, window=Window(c0, r0, c1 - c0, r1 - r0))
    shifted = [GroundControlPoint(row=g.row - r0, col=g.col - c0, x=g.x, y=g.y, z=g.z) for g in gcps]
    dst = np.zeros(shape, np.float32)
    reproject(a.astype(np.float32), dst, gcps=shifted, src_crs=gcrs, dst_transform=tr, dst_crs="EPSG:3857",
              resampling=Resampling.bilinear, src_nodata=0, dst_nodata=0)
    return np.clip(dst, 0, 255).astype(np.uint8)


def offsets(n):
    if n <= WIN:
        return [0]
    return list(range(0, n - WIN, WIN - 2 * PAD)) + [n - WIN]


@torch.no_grad()
def detect(model, img, device):
    """Sliding windows as in their apply_model, keeping each box only where its window is not padding."""
    h, w = img.shape[1:]
    x = torch.from_numpy(np.pad(img, ((0, 0), (0, max(0, WIN - h)), (0, max(0, WIN - w)))))
    H, W = x.shape[1:]
    hits = []
    for ro in offsets(H):
        for co in offsets(W):
            out = model([x[:, ro:ro + WIN, co:co + WIN].to(device).float() / 255])[0][0]
            lo_c = 0 if co == 0 else PAD - OVERLAP
            lo_r = 0 if ro == 0 else PAD - OVERLAP
            hi_c = WIN if co >= W - WIN else WIN - PAD + OVERLAP
            hi_r = WIN if ro >= H - WIN else WIN - PAD + OVERLAP
            for b, s in zip(out["boxes"].tolist(), out["scores"].tolist()):
                c, r = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
                if s >= CONF and lo_c <= c <= hi_c and lo_r <= r <= hi_r:
                    hits.append((ro + r, co + c, s))
    return nms([p for p in hits if p[0] < h and p[1] < w])  # drop hits in the zero padding


def nms(hits):
    keep = []
    for r, c, s in sorted(hits, key=lambda p: -p[2]):
        if all((r - kr) ** 2 + (c - kc) ** 2 > NMS_PX ** 2 for kr, kc, _ in keep):
            keep.append((r, c, s))
    return keep


def water_3857(aoi, tr, shape):
    crs, wtr, _ = ds.grid(aoi)
    w = np.load(INTERIM / "s1" / f"water_{aoi}.npy").astype(np.uint8)
    dst = np.zeros(shape, np.uint8)
    reproject(w, dst, src_transform=wtr, src_crs=crs, dst_transform=tr, dst_crs="EPSG:3857",
              resampling=Resampling.nearest)
    return dst.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi", nargs="*", default=["gate"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", nargs="*", default=None, help="run only these RTC scene ids")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(INTERIM / "stac_index.parquet")
    idx = idx[(idx.collection == "sentinel-1-rtc") & (idx.aoi_coverage >= 0.2) & idx.aoi.isin(args.aoi)]
    if args.ids:
        idx = idx[idx.id.isin(args.ids)]
    log = OUT / "scenes.csv"
    if log.exists():
        done = pd.read_csv(log)
        done = set(map(tuple, done.loc[done.status == "ok", ["aoi", "scene_id"]].values))
        idx = idx[[(a, s) not in done for a, s in zip(idx.aoi, idx.id)]]
    idx = idx.sort_values(["aoi", "datetime"])
    if args.limit:
        idx = idx.head(args.limit)
    print(f"{len(idx)} box-scene pairs to run", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(device)
    cat = pystac_client.Client.open(ds.STAC)
    grids = {a: grid(a) for a in idx.aoi.unique()}
    water = {a: water_3857(a, *grids[a]) for a in grids}
    new = not log.exists()
    sf = open(log, "a", newline="", encoding="utf-8")
    df = open(OUT / "detections.csv", "a", newline="", encoding="utf-8")
    sw = csv.writer(sf)
    dw = csv.writer(df)
    if new:
        sw.writerow(["aoi", "scene_id", "datetime", "status", "n_det", "exposure", "seconds"])
        dw.writerow(["aoi", "scene_id", "datetime", "row", "col", "lon", "lat", "score"])
    t0 = time.time()
    for k, r in enumerate(idx.itertuples(), 1):
        start, status, dets, exposure = time.time(), "ok", [], 0.0
        tr, shape = grids[r.aoi]
        try:
            item = next(cat.search(collections=["sentinel-1-grd"], ids=[r.id.removesuffix("_rtc")]).items(), None)
            if item is None:
                raise LookupError("no GRD item")
            item = pc.sign(item)
            with rasterio.Env(**ds.GDAL):
                img = np.stack([read_grd(item.assets[b].href, r.aoi, tr, shape) for b in ("vh", "vv")])
            valid = (img[1] > 0) & water[r.aoi]
            exposure = valid.sum() / max(1, water[r.aoi].sum())
            dets = [d for d in detect(model, img, device) if valid[int(d[0]), int(d[1])]]
        except Exception as exc:  # one bad scene must not stop a run of hundreds
            status = f"error: {type(exc).__name__}: {str(exc)[:120]}"
        to_ll = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
        for row, col, s in dets:
            lon, lat = to_ll.transform(tr.c + (col + 0.5) * tr.a, tr.f + (row + 0.5) * tr.e)
            dw.writerow([r.aoi, r.id, r.datetime.isoformat(), round(row, 1), round(col, 1), round(lon, 6),
                         round(lat, 6), round(s, 4)])
        sw.writerow([r.aoi, r.id, r.datetime.isoformat(), status, len(dets), round(float(exposure), 4),
                     round(time.time() - start, 1)])
        df.flush()
        sf.flush()
        if k % 10 == 0 or status != "ok":
            print(f"{k}/{len(idx)}, {k / (time.time() - t0) * 3600:.0f}/h, {r.id[17:25]} {status} {len(dets)}",
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
