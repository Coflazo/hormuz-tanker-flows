"""Second detector for the pre-registered swap: AI2's Sentinel-1 Faster R-CNN (allenai/vessel-detection-sentinels,
Apache-2.0) run on the GPU over the same scenes the CFAR run uses, with their attribute model for hull length.

Their pipeline wants whole SAFE products from Copernicus. I feed it the same input from Planetary Computer instead:
the GRD amplitude warped onto Web Mercator at zoom 13 (9.55 m) with the scene's GCPs, rounded and clipped to 0..255
as uint8 in the order vh, vv. The two latest earlier passes on the same relative orbit go in as history channels,
like in their training data. Their defaults for the rest: 2048 px windows, 400 px padding, score 0.9, NMS at 10 px
and 120 px crops for the attributes.
"""
import argparse
import csv
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # cuBLAS is only deterministic with this set before CUDA starts

import numpy as np
import pandas as pd
import planetary_computer as pc
import pystac_client
import rasterio
import torch
import torchvision
from pyproj import Transformer
from rasterio.control import GroundControlPoint
from rasterio.transform import GCPTransformer, array_bounds, from_origin
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import Window

import detect_s1 as ds
from config import AOIS, INTERIM, ROOT

EXT = ROOT / "external"
REPO = EXT / "vessel-detection-sentinels"
OUT = INTERIM / "ai2"
CACHE = OUT / "cache"
PX = 40075016.685578488 / 512 / 2 ** 13
WIN, PAD, OVERLAP, CONF, NMS_PX, CROP = 2048, 400, 20, 0.9, 10, 120
# Fetching a scene can take five minutes while the GPU is done in ten seconds, hence the fetch threads. AHEAD
# stops at 12 because every cached scene takes about 100 MB of disk.
FETCH, AHEAD = 4, 12
# The LFS hashes from the pointer files in their repo.
WEIGHTS = {"s1_frcnn_cmp2_3dff445.pth": "b2b906c1dff8311a50147237a4989766afcc7d1adff34f5ac05afb03dbef6084",
           "s1_attr_c34aa37.pth": "bf86a6e5d8a5705da26effe9ffdf708367cc5e47f27e38d71c2388bd05e03413"}


def manifest(device):
    got = {n: hashlib.sha256((EXT / "weights" / n).read_bytes()).hexdigest() for n in WEIGHTS}
    bad = [n for n in WEIGHTS if got[n] != WEIGHTS[n]]
    if bad:
        raise SystemExit(f"weights differ from their LFS hash: {bad}")
    sha = subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    m = {"repo": "allenai/vessel-detection-sentinels", "commit": sha, "weights_sha256": got, "torch": torch.__version__,
         "cuda": torch.version.cuda, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
         "cudnn_deterministic": torch.backends.cudnn.deterministic,
         "settings": dict(win=WIN, pad=PAD, overlap=OVERLAP, conf=CONF, nms_px=NMS_PX, crop=CROP, px_m=PX, history=2)}
    (OUT / "manifest.json").write_text(json.dumps(m, indent=2))


def load_model(device):
    # Their models/__init__.py pulls in the training stack, so the package is registered by hand and only
    # frcnn_cmp2 and the frcnn module it needs get imported.
    spec = importlib.machinery.ModuleSpec("ai2models", None, is_package=True)
    pkg = importlib.util.module_from_spec(spec)
    pkg.__path__ = [str(REPO / "src" / "models")]
    sys.modules["ai2models"] = pkg
    from ai2models.frcnn_cmp2 import FasterRCNNModel
    cfg = json.loads((REPO / "data" / "model_artifacts" / "sentinel-1" / "frcnn_cmp2" / "3dff445" / "cfg.json").read_text())
    model = FasterRCNNModel({"Options": cfg["Options"], "Data": cfg["Data"], "Example": [torch.zeros(2, WIN, WIN), None]})
    state = torch.load(EXT / "weights" / "s1_frcnn_cmp2_3dff445.pth", map_location=device, weights_only=True)
    model.load_state_dict(state)
    return model.to(device).eval()


def load_attr(device):
    # Their class first downloads ImageNet weights that best.pth then overwrites. These are the same layers without
    # that download, and strict loading fails if any of them differ.
    m = torchvision.models.resnet50(weights=None)
    m.conv1 = torch.nn.Conv2d(2, 64, kernel_size=7, stride=2, padding=3, bias=False)
    m.fc = torch.nn.Sequential(torch.nn.Linear(2048, 256), torch.nn.ReLU(), torch.nn.Linear(256, 21))
    state = torch.load(EXT / "weights" / "s1_attr_c34aa37.pth", map_location=device, weights_only=True)
    m.load_state_dict({k.removeprefix("resnet."): v for k, v in state.items()})
    return m.to(device).eval()


def grid(aoi):
    """The zoom 13 grid over the box with PAD pixels added on every side, so a ship on the box edge still has sea
    around it in its window."""
    x0, y0, x1, y1 = transform_bounds("EPSG:4326", "EPSG:3857", *AOIS[aoi])
    x0, y1 = np.floor(x0 / PX) * PX - PAD * PX, np.ceil(y1 / PX) * PX + PAD * PX
    shape = (int(np.ceil((y1 - y0) / PX)) + PAD, int(np.ceil((x1 - x0) / PX)) + PAD)
    return from_origin(x0, y1, PX, PX), shape


def read_grd(href, tr, shape):
    with rasterio.open(href) as src:
        gcps, gcrs = src.gcps
        lon0, lat0, lon1, lat1 = transform_bounds("EPSG:3857", "EPSG:4326", *array_bounds(*shape, tr))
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
    return np.clip(np.rint(dst), 0, 255).astype(np.uint8)


def image(cat, scene_id, aoi, tr, shape):
    """vh and vv of one scene on the box grid. A scene is read from the network once and then serves as history for
    the next two passes on its orbit from the cache."""
    f = CACHE / f"{aoi}_{scene_id}.npy"
    if f.exists():
        return np.load(f)
    item = next(cat.search(collections=["sentinel-1-grd"], ids=[scene_id.removesuffix("_rtc")]).items(), None)
    if item is None:
        raise LookupError(f"no GRD item for {scene_id}")
    item = pc.sign(item)
    with rasterio.Env(**ds.GDAL):
        img = np.stack([read_grd(item.assets[b].href, tr, shape) for b in ("vh", "vv")])
    tmp = f.with_suffix(".part")
    with open(tmp, "wb") as fh:
        np.save(fh, img)
    os.replace(tmp, f)  # if the run dies mid write, only the .part file is broken
    return img


def history(ok, key, when):
    """The two latest scenes on the same box and relative orbit that ran ok before this one, newest first."""
    return [i for t, i in sorted(ok.get(key, [])) if t < when][-2:][::-1]


def prune(ok, aoi, pending):
    keep = {f"{aoi}_{i}.npy" for k, v in ok.items() if k[0] == aoi for _, i in sorted(v)[-2:]}
    keep |= {f"{aoi}_{i}.npy" for i in pending}
    for f in CACHE.glob(f"{aoi}_*.npy"):
        if f.name not in keep:
            f.unlink()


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


@torch.no_grad()
def attributes(model, img, dets, device):
    """Length and width in metres from their attribute model, on the 120 px crop of vh and vv around each detection."""
    half, out = CROP // 2, []
    for k in range(0, len(dets), 32):
        crops = []
        for r, c, _ in dets[k:k + 32]:
            r, c = int(np.clip(int(r), half, img.shape[1] - half)), int(np.clip(int(c), half, img.shape[2] - half))
            crops.append(torch.from_numpy(img[:2, r - half:r + half, c - half:c + half]))
        o = model(torch.stack(crops).to(device).float() / 255)
        out += (100 * o[:, :2]).cpu().tolist()
    return out


def water_3857(aoi, tr, shape):
    crs, wtr, _ = ds.grid(aoi)
    w = np.load(INTERIM / "s1" / f"water_{aoi}.npy").astype(np.uint8)
    dst = np.zeros(shape, np.uint8)  # the PAD margin stays 0, so nothing outside the box is counted
    reproject(w, dst, src_transform=wtr, src_crs=crs, dst_transform=tr, dst_crs="EPSG:3857",
              resampling=Resampling.nearest)
    return dst.astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aoi", nargs="*", default=["gate"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ids", nargs="*", default=None, help="run only these RTC scene ids")
    ap.add_argument("--since", default="2018-12-01", help="the flow index starts in 2019 and needs two passes before it")
    args = ap.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    idx = pd.read_parquet(INTERIM / "stac_index.parquet")
    idx = idx[(idx.collection == "sentinel-1-rtc") & (idx.aoi_coverage >= 0.2) & idx.aoi.isin(args.aoi)]
    log = OUT / "scenes.csv"
    ok, done = {}, set()
    if log.exists():
        prev = pd.read_csv(log, parse_dates=["datetime"])
        for r in prev[prev.status == "ok"].itertuples():
            ok.setdefault((r.aoi, r.relative_orbit), []).append((r.datetime, r.scene_id))
            done.add((r.aoi, r.scene_id))
    idx = idx[np.array([(a, s) not in done for a, s in zip(idx.aoi, idx.id)]) & (idx.datetime >= pd.Timestamp(args.since, tz="UTC"))]
    if args.ids:
        idx = idx[idx.id.isin(args.ids)]
    idx = idx.sort_values(["aoi", "datetime"])
    if args.limit:
        idx = idx.head(args.limit)
    print(f"{len(idx)} box-scene pairs to run", flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("no CUDA, so this runs on the CPU and will take days", file=sys.stderr, flush=True)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    manifest(device)
    model, attr = load_model(device), load_attr(device)
    cat = pystac_client.Client.open(ds.STAC)
    grids = {a: grid(a) for a in idx.aoi.unique()}
    water = {a: water_3857(a, *grids[a]) for a in grids}
    new = not log.exists()
    sf = open(log, "a", newline="", encoding="utf-8")
    df = open(OUT / "detections.csv", "a", newline="", encoding="utf-8")
    sw = csv.writer(sf)
    dw = csv.writer(df)
    if new:
        sw.writerow(["aoi", "scene_id", "datetime", "platform", "relative_orbit", "history", "status", "n_det",
                     "exposure", "seconds"])
        dw.writerow(["aoi", "scene_id", "datetime", "row", "col", "lon", "lat", "score", "length_m", "width_m"])
    to_ll = Transformer.from_crs("EPSG:3857", "EPSG:4326", always_xy=True)
    t0 = time.time()
    rows = list(idx.itertuples())
    pool = ThreadPoolExecutor(FETCH)
    fetch = lambda j: pool.submit(image, cat, rows[j].id, rows[j].aoi, *grids[rows[j].aoi])
    ahead = {j: fetch(j) for j in range(min(AHEAD, len(rows)))}
    for k, r in enumerate(rows, 1):
        if k - 1 + AHEAD < len(rows):
            ahead[k - 1 + AHEAD] = fetch(k - 1 + AHEAD)
        now = ahead.pop(k - 1)
        start, status, dets, sizes, exposure = time.time(), "ok", [], [], 0.0
        tr, shape = grids[r.aoi]
        key = (r.aoi, r.relative_orbit)
        hist = history(ok, key, r.datetime)
        try:
            img = np.concatenate([now.result(), *(image(cat, i, r.aoi, tr, shape) for i in hist)])
            valid = (img[1] > 0) & water[r.aoi]
            exposure = valid.sum() / max(1, water[r.aoi].sum())
            dets = [d for d in detect(model, img, device) if valid[int(d[0]), int(d[1])]]
            sizes = attributes(attr, img, dets, device) if dets else []
        except Exception as exc:  # one bad scene must not stop a run of hundreds
            status, dets = f"error: {type(exc).__name__}: {str(exc)[:120]}", []
        for (row, col, s), (length, width) in zip(dets, sizes):
            lon, lat = to_ll.transform(tr.c + (col + 0.5) * tr.a, tr.f + (row + 0.5) * tr.e)
            dw.writerow([r.aoi, r.id, r.datetime.isoformat(), round(row, 1), round(col, 1), round(lon, 6),
                         round(lat, 6), round(s, 4), round(length, 1), round(width, 1)])
        df.flush()
        sw.writerow([r.aoi, r.id, r.datetime.isoformat(), r.platform.upper(), r.relative_orbit, " ".join(hist),
                     status, len(dets), round(float(exposure), 4), round(time.time() - start, 1)])
        sf.flush()
        if status == "ok":
            ok.setdefault(key, []).append((r.datetime, r.id))
        prune(ok, r.aoi, {rows[j].id for j in ahead})
        if k % 10 == 0 or status != "ok":
            print(f"{k}/{len(idx)}, {k / (time.time() - t0) * 3600:.0f}/h, {r.id[17:25]} {len(hist)} past, {status} "
                  f"{len(dets)}", flush=True)
    pool.shutdown()
    return 0


if __name__ == "__main__":
    sys.exit(main())
