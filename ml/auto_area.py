#!/usr/bin/env python3
"""Automated tracks, step 1: the analysis area for one convective day (12Z day D to 12Z day D+1).

Takes SPC's 1300Z Day 1 categorical outlook issued on day D, keeps the whole general-thunder area (TSTM and
every higher category; since 8 Dec 2026, before that Marginal or greater), and grows it by
BUFFER_KM (distances in the CONUS Albers projection, EPSG:5070). Separate risk areas become separate
model runs; areas whose bounding boxes overlap are run together. MRMS only comes in rectangles, so each
run downloads its area's bounding box, but detections outside the buffered shape are discarded later
(ml/predict_day.py --restrict) and the shape's boundary is the "edge" for edge flags.

Writes to --out:
  area.geojson            the buffered thunder area (one feature per run, property "job")
  area_<job>.geojson      that run's part of the area (used as ML_REGION)
  jobs.json               [{"job", "box": "lat0,lat1,lon0,lon1", "region": path, "mpix", "parts"}]
                          parts: machines the detection is split across in time (~DETECT_MIN minutes each)
  outlook.json            status ("ok" | "no_tstm" | "no_outlook"), highest category, source URL

  python ml/auto_area.py --day 20261205 --out auto-work
"""
from __future__ import annotations

import argparse
import io
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import requests

BUFFER_KM = 100.0
SIMPLIFY_KM = 2.0
DX = 0.005                                   # MRMS AzShear grid, degrees
CATS = ["TSTM", "MRGL", "SLGT", "ENH", "MDT", "HIGH"]
KEEP = set(CATS)                             # general thunder or greater
MIN_PER_MPIX = 13.5                          # detection time on a GitHub runner, 24 h of 4-min frames
DETECT_MIN = float(os.environ.get("DETECT_MIN") or 75)   # target minutes per detection machine
ARCH = "https://www.spc.noaa.gov/products/outlook/archive"


def get(url):
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "supercell-site automated tracks"})
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def outlook(day: str):
    """(features as [(label, shapely geometry)], url) of the 1300Z Day 1 categorical outlook, or ([], None)."""
    from shapely.geometry import shape
    y = day[:4]
    for name in (f"day1otlk_{day}_1300_cat.nolyr.geojson", f"day1otlk_{day}_1300_cat.lyr.geojson"):
        r = get(f"{ARCH}/{y}/{name}")
        if r is not None:
            try:
                g = r.json()
            except ValueError:
                continue
            feats = [(str(f["properties"].get("LABEL", "")).upper(), shape(f["geometry"]))
                     for f in g.get("features", []) if f.get("geometry")]
            return feats, f"{ARCH}/{y}/{name}"
    r = get(f"{ARCH}/{y}/day1otlk_{day}_1300-shp.zip")     # older days: shapefile only
    if r is not None and r.content[:2] == b"PK":
        import shapefile
        z = zipfile.ZipFile(io.BytesIO(r.content))
        stem = next((n[:-4] for n in z.namelist() if n.endswith("_cat.shp")), None)
        if stem:
            sf = shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), shx=io.BytesIO(z.read(stem + ".shx")),
                                  dbf=io.BytesIO(z.read(stem + ".dbf")))
            feats = [(str(sr.record.as_dict().get("LABEL", "")).upper(), shape(sr.shape.__geo_interface__))
                     for sr in sf.iterShapeRecords() if sr.shape.points]
            return feats, f"{ARCH}/{y}/day1otlk_{day}_1300-shp.zip"
    return [], None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--out", default="auto-work")
    ap.add_argument("--buffer-km", type=float, default=BUFFER_KM)
    ap.add_argument("--min-cat", default="TSTM", choices=CATS, help="lowest category kept (backfill: MRGL)")
    ap.add_argument("--region", default=None, help="GeoJSON of states: run only if the kept outlook touches them, "
                    "and analyse only within --region-km of them (backfill: ml/static/southeast_states.geojson)")
    ap.add_argument("--region-km", type=float, default=100.0)
    a = ap.parse_args()
    from pyproj import Transformer
    from shapely.geometry import mapping
    from shapely.ops import transform, unary_union

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    feats, url = outlook(a.day)
    info = {"day": a.day, "source": url, "buffer_km": a.buffer_km}
    if url is None:
        info.update(status="no_outlook", max_cat=None)
    labels = [lab for lab, _ in feats]
    info["max_cat"] = max((lab for lab in labels if lab in CATS), key=CATS.index, default=None)
    keep_cats = set(CATS[CATS.index(a.min_cat):])
    keep = [g for lab, g in feats if lab in keep_cats]
    info["min_cat"] = a.min_cat
    region = None
    if a.region:
        from shapely.geometry import shape as _shape
        region = unary_union([_shape(f["geometry"]).buffer(0) for f in json.loads(Path(a.region).read_text())["features"]])
        info["region"] = Path(a.region).name
        if keep and not unary_union([g.buffer(0) for g in keep]).intersects(region):
            keep = []
            info["outside_region"] = True
    jobs = []
    if url is not None and not keep:
        info["status"] = ("no_tstm" if a.min_cat == "TSTM" else f"no_{a.min_cat.lower()}") + ("_in_region" if a.region else "")
    elif keep:
        fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform
        inv = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True).transform
        area = unary_union([transform(fwd, g.buffer(0)) for g in keep]).buffer(a.buffer_km * 1000, resolution=24)
        if region is not None:   # only the part near the region's states
            area = area.intersection(transform(fwd, region).buffer(a.region_km * 1000, resolution=24))
        area = area.simplify(SIMPLIFY_KM * 1000)
        parts = list(area.geoms) if hasattr(area, "geoms") else [area]
        parts = [transform(inv, p) for p in parts if p.geom_type == "Polygon" and p.area > 1e8]   # >= 100 km2
        # areas whose bounding boxes overlap are run together (one download, no duplicate tracks)
        groups = [[p] for p in parts]
        merged = True
        while merged:
            merged = False
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    bi, bj = unary_union(groups[i]).bounds, unary_union(groups[j]).bounds
                    if bi[0] <= bj[2] and bj[0] <= bi[2] and bi[1] <= bj[3] and bj[1] <= bi[3]:
                        groups[i] += groups.pop(j); merged = True
                        break
                if merged:
                    break
        feats_out = []
        for k, grp in enumerate(sorted(groups, key=lambda g: -unary_union(g).area)):
            geom = unary_union(grp)
            lo0, la0, lo1, la1 = geom.bounds
            lo0, la0 = math.floor(lo0 / 0.01) * 0.01 - 0.05, math.floor(la0 / 0.01) * 0.01 - 0.05
            lo1, la1 = math.ceil(lo1 / 0.01) * 0.01 + 0.05, math.ceil(la1 / 0.01) * 0.01 + 0.05
            la0, la1 = max(la0, 20.01), min(la1, 54.99)       # MRMS CONUS domain: 20-55 N, 130-60 W
            lo0, lo1 = max(lo0, -129.99), min(lo1, -60.01)
            mpix = (la1 - la0) / DX * (lo1 - lo0) / DX / 1e6
            f = {"type": "Feature", "properties": {"job": k, "name": f"area {k}"}, "geometry": mapping(geom)}
            (out / f"area_{k}.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [f]}))
            feats_out.append(f)
            jobs.append({"job": k, "box": f"{la0:.2f},{la1:.2f},{lo0:.2f},{lo1:.2f}", "region": f"area_{k}.geojson",
                         "mpix": round(mpix, 1), "parts": max(1, math.ceil(mpix * MIN_PER_MPIX / DETECT_MIN))})
        (out / "area.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": feats_out}))
        info["status"] = "ok"
    info["jobs"] = len(jobs)
    info["mpix"] = round(sum(j["mpix"] for j in jobs), 1)
    (out / "jobs.json").write_text(json.dumps(jobs, indent=1))
    (out / "outlook.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info), json.dumps(jobs))


if __name__ == "__main__":
    sys.exit(main())
