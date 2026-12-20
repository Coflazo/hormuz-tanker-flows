"""Lists every Sentinel-1 and Sentinel-2 scene over each box up to the cutoff.

It runs first because the number of scenes per box decides how much the detection run has to download.
"""
import sys

import pandas as pd
from pystac_client import Client
from shapely.geometry import box, shape

from config import AOIS, CUTOFF, INTERIM

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1"
START = "2017-01-01"
COLLECTIONS = {
    "sentinel-1-rtc": {},
    "sentinel-1-grd": {},
    # Cloud cover is given for the whole scene, so 30% still lets in scenes whose clouds sit over land and the box mask sorts it out later.
    "sentinel-2-l2a": {"eo:cloud_cover": {"lt": 30}},
}


def index(client, collection, aoi_name, bbox, query):
    aoi = box(*bbox)
    search = client.search(collections=[collection], bbox=bbox, datetime=f"{START}/{CUTOFF}T23:59:59Z",
                           query=query or None, limit=500)
    rows = []
    for it in search.items_as_dicts():
        p = it["properties"]
        geom = shape(it["geometry"])
        rows.append({
            "id": it["id"], "datetime": p["datetime"], "collection": collection, "aoi": aoi_name,
            "platform": p.get("platform"), "orbit_state": p.get("sat:orbit_state"),
            "relative_orbit": p.get("sat:relative_orbit"), "cloud_cover": p.get("eo:cloud_cover"),
            # Partial overlaps still count, but the flow model needs to know how much of the box was seen.
            "aoi_coverage": round(geom.intersection(aoi).area / aoi.area, 4),
        })
    return rows


def main():
    INTERIM.mkdir(parents=True, exist_ok=True)
    client = Client.open(STAC)
    rows = []
    for collection, query in COLLECTIONS.items():
        for name, bbox in AOIS.items():
            got = index(client, collection, name, bbox, query)
            print(f"{collection:16s} {name:11s} {len(got):6d} scenes", flush=True)
            rows += got
    df = pd.DataFrame(rows)
    df["datetime"] = pd.to_datetime(df["datetime"], utc=True, format="ISO8601")
    df.to_parquet(INTERIM / "stac_index.parquet", index=False)
    full = df[df["aoi_coverage"] >= 0.95]
    print("\nscenes covering >=95% of the box, by year:")
    print(full.groupby([full["collection"], full["aoi"], full["datetime"].dt.year]).size().unstack(fill_value=0).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
