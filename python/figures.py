"""Figures for the paper. Each one is a function, and `python figures.py name` draws it into paper/figures."""
import json
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle
from shapely.geometry import box, shape

import prometheus_style as ps
from config import AOIS, CALIBRATION, CUTOFF, INTERIM, RAW, RESULTS, ROOT

OUT = ROOT / "paper" / "figures"
WIDTH = 6.38  # inches, the text width of the paper class
LABELS = {"gate": "Gate", "fujairah": "Fujairah", "yanbu": "Yanbu", "ras_tanura": "Ras Tanura", "kharg": "Kharg",
          "malacca": "Malacca (placebo)"}
# Charts of prices or PortWatch stop at the end of calibration until the spec is frozen; --full draws the holdout too.
END = CUTOFF if "--full" in sys.argv else CALIBRATION[1]
START = "2019-01-01"


def land(bounds):
    geo = json.loads((RAW / "naturalearth" / "ne_10m_land.geojson").read_text(encoding="utf-8"))
    clip = box(*bounds)
    parts = []
    for f in geo["features"]:
        g = shape(f["geometry"]).intersection(clip)
        parts += list(getattr(g, "geoms", [g])) if not g.is_empty else []
    return [p for p in parts if p.geom_type == "Polygon"]


def draw_map(ax, bounds, names, offsets):
    for p in land(bounds):
        x, y = p.exterior.xy
        ax.fill(x, y, color=ps.LIGHT, lw=0)
    for k in names:
        x0, y0, x1, y1 = AOIS[k]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec=ps.RED, lw=1.2))
        dx, dy, ha = offsets[k]
        ax.annotate(LABELS[k], ((x0 + x1) / 2, (y0 + y1) / 2), xytext=(dx, dy), textcoords="offset points", ha=ha,
                    fontsize=8, color=ps.INK, arrowprops=dict(arrowstyle="-", color=ps.WARM, lw=0.6))
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    ax.set_aspect(1 / np.cos(np.radians((bounds[1] + bounds[3]) / 2)))
    ax.grid(False)
    ax.tick_params(labelsize=7)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:.0f}°E")
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}°N")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_color(ps.GREY)
        s.set_linewidth(0.6)


def areas():
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), gridspec_kw={"width_ratios": [4.2, 1]})
    draw_map(a, (34, 20, 60, 31.5), ["yanbu", "ras_tanura", "kharg", "gate", "fujairah"],
             {"yanbu": (18, 22, "left"), "ras_tanura": (-14, -26, "right"), "kharg": (-14, 12, "right"),
              "gate": (-10, 22, "right"), "fujairah": (-16, -24, "right")})
    draw_map(b, (98.5, 0.5, 103.5, 6.0), ["malacca"], {"malacca": (0, 34, "center")})
    for ax, (x, y, s) in [(a, (52.3, 27.6, "Persian Gulf")), (a, (38.2, 21.2, "Red Sea")),
                          (a, (58.2, 24.4, "Gulf of Oman"))]:
        ax.text(x, y, s, fontsize=7, color=ps.WARM, style="italic", ha="center")
    fig.tight_layout(w_pad=1.0)
    return fig


def pick_pair(aoi, before, after):
    """Two scenes from the same orbit track that cover the box fully, as close as possible to the two dates."""
    import pandas as pd
    s = pd.read_parquet(INTERIM / "stac_index.parquet")
    s = s[(s.collection == "sentinel-1-rtc") & (s.aoi == aoi) & (s.aoi_coverage >= 0.95)]
    near = lambda d, df: df.iloc[(df.datetime.dt.tz_localize(None) - pd.Timestamp(d)).abs().argsort()[:1]]
    a = near(after, s)
    b = near(before, s[(s.relative_orbit == a.relative_orbit.iloc[0]) & (s.orbit_state == a.orbit_state.iloc[0])])
    return b.iloc[0], a.iloc[0]


def sar_gate(before="2025-11-15", after="2026-11-15"):
    import pystac_client
    import detect_s1 as ds
    cat = pystac_client.Client.open(ds.STAC)
    water = np.load(INTERIM / "s1" / "water_gate.npy")
    crs, tr, shape = ds.grid("gate")
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, 3.35))
    for ax, row in zip(axes, pick_pair("gate", before, after)):
        item = next(cat.search(collections=["sentinel-1-rtc"], ids=[row.id]).items())
        dets, _ = ds.run_scene(item, "gate", water)
        vv = ds.read_band(ds.pc.sign(item).assets["vv"].href, crs, tr, shape)
        with np.errstate(divide="ignore", invalid="ignore"):
            db = 10 * np.log10(vv)
        ax.imshow(np.where(water, db, np.nan), cmap="gray", vmin=-26, vmax=-2, interpolation="nearest")
        ax.imshow(np.where(water, np.nan, 1.0), cmap=plt.matplotlib.colors.ListedColormap([ps.LIGHT]),
                  interpolation="nearest")
        ax.scatter(dets["col"], dets["row"], s=14, facecolors="none", edgecolors=ps.EVENT, linewidths=0.9)
        ax.set_title(f"{row.datetime:%d %b %Y}, {len(dets)} CFAR detections", fontsize=8.5, color=ps.INK)
        ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        x1 = shape[1] - 40  # a 10 km bar is 500 pixels at 20 m
        ax.plot([x1 - 500, x1], [40, 40], color="white", lw=2.2, solid_capstyle="butt")
        ax.text(x1 - 250, 75, "10 km", color="white", fontsize=7, ha="center", va="top")
        for s in ax.spines.values():
            s.set_visible(True); s.set_color(ps.GREY); s.set_linewidth(0.6)
        print(row.id, len(dets))
    fig.tight_layout(w_pad=0.8)
    return fig


def lanes(folder=INTERIM / "s1"):
    import flow_index as fi
    from matplotlib.colors import LinearSegmentedColormap, LogNorm
    scenes, det = fi.load(folder)
    scenes = scenes[scenes.datetime < pd.Timestamp(CALIBRATION[1], tz="UTC") + pd.Timedelta(days=1)]
    det = det[det.scene_id.isin(scenes.scene_id)]
    cmap = LinearSegmentedColormap.from_list("pc", [ps.ROSE, ps.RED, ps.WINE])
    norm = LogNorm(vmin=0.005, vmax=1, clip=True)  # one scale for every box, or the colour bar would only fit one
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 4.6))
    for ax, aoi in zip(axes.flat, AOIS):
        x0, y0, x1, y1 = AOIS[aoi]
        for poly in land((x0, y0, x1, y1)):
            ax.fill(*poly.exterior.xy, color=ps.LIGHT, lw=0)
        d, _ = fi.clean(scenes, det, aoi) if (det.aoi == aoi).any() else (det.iloc[:0], 0)
        if len(d):
            # Hits per scene that saw the cell, so a box imaged twice as often does not look twice as busy.
            n = int((scenes.aoi == aoi).sum())
            ax.hexbin(d.lon, d.lat, gridsize=45, extent=(x0, x1, y0, y1), cmap=cmap, mincnt=1, linewidths=0,
                          norm=norm, C=np.full(len(d), 1 / n), reduce_C_function=np.sum)
        ax.set_title(f"{LABELS[aoi]}, {int((scenes.aoi == aoi).sum())} scenes", fontsize=8)
        ax.set_xlim(x0, x1)
        ax.set_ylim(y0, y1)
        ax.set_aspect(1 / np.cos(np.radians((y0 + y1) / 2)))
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(ps.LIGHT)
    fig.colorbar(plt.cm.ScalarMappable(norm, cmap), ax=axes, shrink=0.7, label="Detections per scene in each cell")
    return fig


def panel():
    return pd.read_parquet(INTERIM / "panel_daily.parquet").loc[START:END]


def curve():
    p = panel()
    fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH, 3.6), sharex=True, height_ratios=[1.3, 1])
    a.plot(p.brent_f1.dropna())
    a.set_ylabel("Brent, front month ($/bbl)")
    b.axhline(0, color=ps.WARM, lw=0.8)
    b.plot(p.dfl.dropna(), lw=0.9)
    b.set_ylabel("Dated minus front ($/bbl)")
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.4)
    return fig


def cot():
    p = panel()
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    ax.axhline(0, color=ps.WARM, lw=0.8)
    for col, name, c in [("cot_mm_net_brent", "Brent", ps.SERIES[0]), ("cot_mm_net_wti", "WTI", ps.SERIES[1])]:
        s = p[col].dropna() * 100
        ax.plot(s.index, s, color=c, label=name)
    ax.set_ylabel("Managed money net long\n(% of open interest)")
    ax.legend(loc="upper left", ncol=2)
    fig.tight_layout()
    return fig


def flow_portwatch():
    pw = pd.read_parquet(INTERIM / "portwatch.parquet")
    pw = pw[pw.portname == "Strait of Hormuz"].set_index("date").sort_index().n_tanker.loc[START:END]
    f = pd.read_parquet(INTERIM / "flow_gate.parquet").loc[START:END]
    fig, (a, b) = plt.subplots(2, 1, figsize=(WIDTH, 3.8), sharex=True)
    a.plot(pw.index, pw, color=ps.ROSE, lw=0.6)
    a.plot(pw.index, pw.rolling(7).mean(), label="7-day mean")
    a.set_ylabel("PortWatch tanker\ntransits per day")
    b.scatter(f.index, f.z, s=4, color=ps.ROSE, linewidths=0)
    b.plot(f.index, f.level)
    b.set_ylabel("Radar count, log rate\n(dots) and level (line)")
    fig.align_ylabels()
    fig.tight_layout(h_pad=0.4)
    return fig


def irf():
    names = {"brent": ("Brent return", "%", 100), "dfl": ("Dated minus front", "$/bbl", 1),
             "ovx": ("OVX", "points", 1), "crack": ("RBOB crack", "$/bbl", 1), "tankers": ("Tanker basket", "%", 100)}
    runs = [(n, RESULTS / f"h3_{t}_gate.csv", c) for n, t, c in
            [("Calibration", "calibration", ps.SERIES[0]), ("Holdout", "holdout", ps.SERIES[1])]]
    runs = [(n, pd.read_csv(f), c) for n, f, c in runs if f.exists()]
    fig, axes = plt.subplots(1, 5, figsize=(WIDTH, 2.3), sharex=True)
    for ax, (key, (title, unit, k)) in zip(axes, names.items()):
        ax.axhline(0, color=ps.WARM, lw=0.8)
        for j, (name, r, c) in enumerate(runs):
            r = r[r.outcome == key]
            x = np.arange(len(r)) + 0.15 * (j - (len(runs) - 1) / 2)
            ax.errorbar(x, r.beta * k, yerr=1.96 * r.se_hac * k, fmt="o", ms=3.5, color=c, lw=1, label=name)
        ax.set_xticks(range(4), ["1", "5", "10", "20"])
        ax.set_title(f"{title}\n({unit})", fontsize=8)
        ax.grid(axis="x", visible=False)
    axes[2].set_xlabel("Horizon (trading days)")
    fig.tight_layout(w_pad=0.6)
    if len(runs) > 1:
        fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    return fig


def surprise():
    """If the local level model holds, the flow surprise is standard normal. Calibration days against the war."""
    from scipy.stats import norm
    f = pd.read_parquet(INTERIM / "flow_gate.parquet").surprise.dropna()
    runs = [("2019 to 2025", f.loc[START:CALIBRATION[1]], ps.SERIES[0]),
            ("March to December 2026", f.loc["2026-03-01":CUTOFF], ps.SERIES[1])]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    bins = np.arange(-7, 4.01, 0.5)
    for name, s, c in runs:
        ax.hist(s, bins=bins, density=True, histtype="step", lw=1.4, color=c, label=f"{name} ({len(s)} days)")
    x = np.linspace(-7, 4, 400)
    ax.plot(x, norm.pdf(x), color=ps.INK, lw=1, ls="--", label="Standard normal")
    ax.axvline(-1, color=ps.WARM, lw=0.8)
    ax.set_xlabel("Flow surprise")
    ax.set_ylabel("Density")
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    fig.tight_layout()
    return fig


def main():
    ps.use(ROOT / "paper" / "fonts")
    OUT.mkdir(parents=True, exist_ok=True)
    for name in [a for a in sys.argv[1:] if not a.startswith("--")] or ["areas"]:
        fig = globals()[name]()
        fig.savefig(OUT / f"{name}.pdf")
        fig.savefig(OUT / f"{name}.png", dpi=200)
        print(OUT / f"{name}.pdf")
    return 0


if __name__ == "__main__":
    sys.exit(main())
