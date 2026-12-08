#!/usr/bin/env python3
"""SPC Day 1 categorical outlooks for the site's days (the map's "SPC Outlook" toggle).

For every day with a track file (hand-made tracks/ and automated tracks-auto/, plus automated days with no
tracks from auto/days.json), downloads SPC's 1630Z Day 1 categorical outlook issued that day from the SPC
archive (layered GeoJSON; older days: shapefile), keeps the polygons (simplified to ~1 km) by category, and
caches them in spc-cache/<day>_1630.json, so each day is downloaded once. A day whose outlook is not in the
archive yet is tried again on later runs for a week. Then writes the page's file:

  site/outlooks.json   {"issue": "1630", "days": {"YYYYMMDD": [{"c": "MRGL", "poly": [[[lat, lon], ...], ...]}, ...]}}
                       categories in drawing order TSTM, MRGL, SLGT, ENH, MDT, HIGH (layered: each covers its
                       full area)

  python scripts/spc_outlook.py --tracks tracks tracks-auto --auto-days auto/days.json --cache spc-cache --out site/outlooks.json
"""
from __future__ import annotations

import argparse
import io
import json
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

ARCH = "https://www.spc.noaa.gov/products/outlook/archive"
CATS = ["TSTM", "MRGL", "SLGT", "ENH", "MDT", "HIGH"]
SIMPLIFY_DEG = 0.01
RETRY_DAYS = 7


def get(url):
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "supercell-site build"})
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def fetch(day: str, issue: str):
    """[(category, shapely geometry)], source URL -- or ([], None) when the archive has no such outlook."""
    from shapely.geometry import shape
    y = day[:4]
    for name in (f"day1otlk_{day}_{issue}_cat.lyr.geojson", f"day1otlk_{day}_{issue}_cat.nolyr.geojson"):
        r = get(f"{ARCH}/{y}/{name}")
        if r is None:
            continue
        try:
            g = r.json()
        except ValueError:
            continue
        return [(str(f["properties"].get("LABEL", "")).upper(), shape(f["geometry"]))
                for f in g.get("features", []) if f.get("geometry")], f"{ARCH}/{y}/{name}"
    r = get(f"{ARCH}/{y}/day1otlk_{day}_{issue}-shp.zip")
    if r is not None and r.content[:2] == b"PK":
        import shapefile
        z = zipfile.ZipFile(io.BytesIO(r.content))
        stem = next((n[:-4] for n in z.namelist() if n.endswith("_cat.shp")), None)
        if stem:
            sf = shapefile.Reader(shp=io.BytesIO(z.read(stem + ".shp")), shx=io.BytesIO(z.read(stem + ".shx")),
                                  dbf=io.BytesIO(z.read(stem + ".dbf")))
            return [(str(sr.record.as_dict().get("LABEL", "")).upper(), shape(sr.shape.__geo_interface__))
                    for sr in sf.iterShapeRecords() if sr.shape.points], f"{ARCH}/{y}/day1otlk_{day}_{issue}-shp.zip"
    return [], None


def rings(geom) -> list:
    """Exterior rings as [[lat, lon], ...] (layered outlooks: each category covers its whole area)."""
    g = geom.buffer(0).simplify(SIMPLIFY_DEG, preserve_topology=True)
    out = []
    for p in (g.geoms if hasattr(g, "geoms") else [g]):
        if p.geom_type == "Polygon" and not p.is_empty:
            out.append([[round(y, 3), round(x, 3)] for x, y in p.exterior.coords])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", nargs="+", default=["tracks"])
    ap.add_argument("--auto-days", default=None, help="auto/days.json (automated days without tracks)")
    ap.add_argument("--cache", default="spc-cache")
    ap.add_argument("--out", default="site/outlooks.json")
    ap.add_argument("--issue", default="1630")
    ap.add_argument("--max-minutes", type=float, default=20)
    a = ap.parse_args()
    t_start = time.time()
    days = set()
    for d in a.tracks:
        days |= {p.stem for p in Path(d).glob("*.csv") if p.stem.isdigit() and len(p.stem) == 8} if Path(d).is_dir() else set()
    if a.auto_days and Path(a.auto_days).exists():
        days |= set(json.loads(Path(a.auto_days).read_text()))
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).date()
    n_new = n_missing = 0
    for day in sorted(days):
        f = cache / f"{day}_{a.issue}.json"
        if f.exists():
            c = json.loads(f.read_text())
            recent = (today - datetime.strptime(day, "%Y%m%d").date()) <= timedelta(days=RETRY_DAYS)
            if c.get("cats") or not recent:      # have it, or gave up on it
                continue
        if (time.time() - t_start) / 60 > a.max_minutes:
            print("time budget reached; the rest next run")
            break
        try:
            feats, url = fetch(day, a.issue)
        except Exception as e:  # noqa: BLE001
            print(f"{day}: download failed ({e}); retrying next run")
            continue
        cats = []
        for cat in CATS:
            rr = [r for lab, g in feats if lab == cat for r in rings(g)]
            if rr:
                cats.append({"c": cat, "poly": rr})
        f.write_text(json.dumps({"day": day, "issue": a.issue, "source": url, "cats": cats}, separators=(",", ":")))
        n_new += 1
        n_missing += url is None
        print(f"{day}: {'not in the archive' if url is None else ', '.join(c['c'] for c in cats) or 'no thunder areas'}")
    out = {"issue": a.issue, "days": {}}
    for day in sorted(days):
        f = cache / f"{day}_{a.issue}.json"
        if f.exists():
            c = json.loads(f.read_text())
            if c.get("source"):
                out["days"][day] = c["cats"]
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, separators=(",", ":")))
    print(f"SPC {a.issue}Z Day 1 outlooks: {len(out['days'])} of {len(days)} days ({n_new} downloaded now, {n_missing} not in the archive) "
          f"-> {a.out} ({Path(a.out).stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
