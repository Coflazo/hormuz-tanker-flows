"""Gets every market and shipping series the paper uses into data/raw, with each file logged in a manifest.

The raw files keep the days after the cutoff too, as the post-mortem will need them, and build_panel.py
cuts them off once when it builds the analysis panel.
"""
import csv
import hashlib
import io
import json
import time
import urllib.parse
import urllib.request
import zipfile
from datetime import datetime, timezone

import pandas as pd
import yfinance as yf

from config import CHOKEPOINTS, RAW

UA = {"User-Agent": "Mozilla/5.0 hormuz-tanker-flows research"}
EIA = "https://www.eia.gov/dnav/pet/hist_xls/{}.xls"
SOURCES = {
    "eia_brent_spot.xls": EIA.format("RBRTEd"),
    "eia_wti_spot.xls": EIA.format("RWTCd"),
    **{f"eia_wti_c{i}.xls": EIA.format(f"RCLC{i}d") for i in range(1, 5)},
    "eia_us_crude_stocks_weekly.xls": EIA.format("WCESTUS1w"),
    "gpr_daily.xls": "https://www.matteoiacoviello.com/gpr_files/data_gpr_daily_recent.xls",
    "cboe_ovx.csv": "https://cdn.cboe.com/api/global/us_indices/daily_prices/OVX_History.csv",
    "eu_oil_bulletin_history.xlsx": "https://energy.ec.europa.eu/document/download/906e60ca-8b6a-44e7-8589-652854d2fd3f_en?filename=Weekly_Oil_Bulletin_Prices_History_maticni_4web.xlsx",
}
YAHOO = ["BZ=F", "CL=F", "RB=F", "HO=F", "FRO", "DHT", "INSW", "TNK", "STNG", "^OVX", "DX-Y.NYB", "^TNX", "EURUSD=X"]
PORTWATCH = "https://services9.arcgis.com/weJ1QsnbMYJlCHdG/arcgis/rest/services/Daily_Chokepoints_Data/FeatureServer/0/query"
CFTC = "https://www.cftc.gov/files/dea/history/fut_disagg_txt_{}.zip"
CFTC_MARKETS = ("067651", "06765T")  # NYMEX WTI and NYMEX Brent last-day financial


def get(url):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        return r.read()


def save(name, data, url, manifest):
    path = RAW / name
    path.write_bytes(data)
    manifest.append({"file": name, "url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                     "retrieved_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    print(f"{name:40s} {len(data):>10,d} bytes", flush=True)


def portwatch(name):
    # ArcGIS caps each page, so walk the offset until a short page comes back.
    rows, offset = [], 0
    while True:
        q = {"where": f"portname='{name}'", "outFields": "*", "orderByFields": "date", "resultOffset": offset,
             "resultRecordCount": 1000, "f": "json"}
        page = json.loads(get(PORTWATCH + "?" + urllib.parse.urlencode(q)))
        feats = [f["attributes"] for f in page.get("features", [])]
        rows += feats
        if len(feats) < 1000:
            return pd.DataFrame(rows)
        offset += 1000


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    manifest, failed = [], []
    for name, url in SOURCES.items():
        try:
            save(name, get(url), url, manifest)
        except Exception as exc:  # keep going, the summary at the end lists what is missing
            failed.append((name, str(exc)))

    for cp in CHOKEPOINTS:
        try:
            df = portwatch(cp)
            save("portwatch_" + cp.lower().replace(" ", "_").replace("-", "_") + ".csv",
                 df.to_csv(index=False).encode(), PORTWATCH + f" where portname='{cp}'", manifest)
        except Exception as exc:
            failed.append((cp, str(exc)))

    for t in YAHOO:
        try:
            df = yf.download(t, start="2015-01-01", end="2026-12-19", auto_adjust=False, progress=False, multi_level_index=False)
            if df.empty:
                raise ValueError("empty frame")
            save("yahoo_" + t.replace("=", "_").replace("^", "").replace(".", "_") + ".csv",
                 df.to_csv().encode(), "yfinance:" + t, manifest)
        except Exception as exc:
            failed.append((t, str(exc)))
        time.sleep(1)

    frames = []
    for year in range(2015, 2027):
        try:
            z = zipfile.ZipFile(io.BytesIO(get(CFTC.format(year))))
            df = pd.read_csv(z.open(z.namelist()[0]), dtype=str, low_memory=False)
            frames.append(df[df["CFTC_Contract_Market_Code"].str.strip().isin(CFTC_MARKETS)])
        except Exception as exc:
            failed.append((f"cftc {year}", str(exc)))
    if frames:
        save("cftc_disagg_crude.csv", pd.concat(frames).to_csv(index=False).encode(), CFTC.format("2015-2026"), manifest)

    with open(RAW / "MANIFEST.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    print(f"\n{len(manifest)} files saved, {len(failed)} failed")
    for name, err in failed:
        print("  FAILED", name, err[:150])


if __name__ == "__main__":
    main()
