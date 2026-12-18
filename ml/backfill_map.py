#!/usr/bin/env python3
"""Reference map of one day's automated tracks, for hand tracking (ml/backfill.py).

States and counties, the analysed area (dashed blue), every mesocyclone track colored by its 3-6 km AzShear
(as on the website), the part traced back along the reflectivity cell in dashed gray, a dashed red outline on
tracks that start or end at the edge of the area or the 12Z-12Z window, and a label at the start of each
mesocyclone: its id (supercell letter + meso number) and first-last time (UTC).

  python ml/backfill_map.py --tracks 20230331.csv --area area.geojson --day 20230331 --out 20230331_map.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

ML_DIR = Path(__file__).resolve().parent
AZ_MAX = 15.0
PLASMA = ["#0d0887", "#41049d", "#6a00a8", "#8f0da4", "#b12a90", "#cc4778", "#e16462", "#f2844b", "#fca636", "#fcce25", "#f0f921"]


def rings(geom):
    parts = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]] if geom["type"] == "Polygon" else []
    for p in parts:
        for r in p:
            yield np.asarray(r, float)


def draw(tracks: pd.DataFrame, day: str, out: Path, area: Path | None = None, note: str = "",
         deployments: list | None = None,
         area_label: str = "Analyzed: SPC 1300Z Marginal-or-higher + 100 km, within 100 km of LA, AR, MS, AL, GA, TN, KY (bold)") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patheffects as pe
    import matplotlib.pyplot as plt
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.lines import Line2D

    cmap = LinearSegmentedColormap.from_list("plasma_site", PLASMA)
    norm = Normalize(0, AZ_MAX)
    tr = tracks.copy()
    tr["t"] = pd.to_datetime(tr.time_utc, utc=True)
    for c in ("lat", "lon", "azshear_3_6km"):
        tr[c] = pd.to_numeric(tr[c], errors="coerce")
    for c in ("edge_start", "edge_end", "stage"):
        tr[c] = tr[c].fillna("").astype(str) if c in tr else ""
    dep = [d for d in (deployments or []) if "lat" in d]
    lats = list(tr.lat) + [d["lat"] for d in dep]
    lons = list(tr.lon) + [d["lon"] for d in dep]
    la0, la1 = min(lats) - 0.6, max(lats) + 0.6
    lo0, lo1 = min(lons) - 0.8, max(lons) + 0.8
    asp = 1 / np.cos(np.radians((la0 + la1) / 2))
    w = 14.0
    h = min(16.0, max(6.0, w * (la1 - la0) * asp / (lo1 - lo0) + 1.2))
    fig, ax = plt.subplots(figsize=(w, h), dpi=150)
    box = (lo0 - 1, lo1 + 1, la0 - 1, la1 + 1)

    def inbox(r):
        return r[:, 0].max() >= box[0] and r[:, 0].min() <= box[1] and r[:, 1].max() >= box[2] and r[:, 1].min() <= box[3]

    for f in json.loads((ML_DIR / "static" / "us_counties.geojson").read_text())["features"]:
        for r in rings(f["geometry"]):
            if inbox(r):
                ax.plot(r[:, 0], r[:, 1], color="#d4d4d4", lw=0.35, zorder=1)
    for f in json.loads((ML_DIR / "static" / "us_states.geojson").read_text())["features"]:
        for r in rings(f["geometry"]):
            if inbox(r):
                ax.plot(r[:, 0], r[:, 1], color="#7a7a7a", lw=0.9, zorder=2)
    if not dep:
        for f in json.loads((ML_DIR / "static" / "southeast_states.geojson").read_text())["features"]:   # the region
            for r in rings(f["geometry"]):
                if inbox(r):
                    ax.plot(r[:, 0], r[:, 1], color="#3d3d3d", lw=1.6, zorder=2.1)
    if area and Path(area).exists():
        for f in json.loads(Path(area).read_text())["features"]:
            for r in rings(f["geometry"]):
                ax.plot(r[:, 0], r[:, 1], color="#2b6cb0", lw=1.0, ls=(0, (6, 4)), zorder=2.5)

    halo = [pe.withStroke(linewidth=2.6, foreground="white")]
    for (sc, mid), gm in tr.groupby(["supercell_id", "meso_id"], sort=False):
        gm = gm.sort_values("t")
        d, b = gm[gm.stage != "back"], gm[gm.stage == "back"]
        if ((gm.edge_start != "") | (gm.edge_end != "")).any():          # start/end likely cut off
            ax.plot(gm.lon, gm.lat, color="#e00000", lw=6.5, ls=(0, (2.2, 1.6)), solid_capstyle="butt", zorder=3)
            ax.plot(gm.lon, gm.lat, color="white", lw=4.2, solid_capstyle="round", zorder=3.2)
        if len(b):
            bb = pd.concat([b, d.head(1)])
            ax.plot(bb.lon, bb.lat, color="#8a8a8a", lw=1.4, ls=(0, (2, 1.6)), zorder=3.5)
        if len(d) >= 2:
            xy = d[["lon", "lat"]].to_numpy()
            v = d["azshear_3_6km"].to_numpy(float)
            seg = np.stack([xy[:-1], xy[1:]], 1)
            vs = np.nanmean(np.stack([v[:-1], v[1:]]), 0)
            cols = [(0.55, 0.55, 0.55, 1) if not np.isfinite(x) else cmap(norm(min(x, AZ_MAX))) for x in vs]
            ax.add_collection(LineCollection(seg, colors=cols, linewidths=2.4, capstyle="round", zorder=4))
        elif len(d) == 1:
            ax.plot(d.lon, d.lat, "o", ms=3, color="#555555", zorder=4)
        s = d.iloc[0] if len(d) else gm.iloc[0]
        e = d.iloc[-1] if len(d) else gm.iloc[-1]
        ax.plot(s.lon, s.lat, "o", ms=3.2, color="#333333", zorder=5)
        ax.annotate(f"{sc}{mid} {s.t:%H%M}–{e.t:%H%M}", (s.lon, s.lat), xytext=(-3, 3), textcoords="offset points",
                    ha="right", va="bottom", fontsize=6.5, fontweight="bold", color="#222222", zorder=6, path_effects=halo)

    if dep:   # LIFT deployment sites: one marker per site, instruments listed
        sites = {}
        for d in dep:
            k = (round(d["lat"], 3), round(d["lon"], 3))
            sites.setdefault(k, []).append(d)
        for (la, lo), ds in sites.items():
            ax.plot(lo, la, marker="X", ms=7, color="#1a7f37", mec="white", mew=0.8, zorder=7)
            t0 = min(x.get("start", "") for x in ds)[11:16].replace(":", "")
            names = sorted({x["instrument"] for x in ds})
            ax.annotate(f"{'/'.join(names)} {t0}", (lo, la), xytext=(5, -4), textcoords="offset points", ha="left",
                        va="top", fontsize=6, color="#1a7f37", zorder=7, path_effects=halo)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cb = fig.colorbar(sm, ax=ax, shrink=0.55, pad=0.01)
    cb.set_label("Peak 3–6 km AzShear within 2 km (10⁻³ s⁻¹; ≥ 15 at top color)")
    ax.set_xlim(lo0, lo1); ax.set_ylim(la0, la1); ax.set_aspect(asp)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    nsc = tr.supercell_id.nunique()
    nm = tr.groupby(["supercell_id", "meso_id"]).ngroups
    d0 = pd.Timestamp(day)
    ax.set_title(f"Automated mesocyclone tracks · 12Z {d0:%-d %b %Y} – 12Z {d0 + pd.Timedelta(days=1):%-d %b %Y} · "
                 f"{nsc} supercells, {nm} mesocyclones" + (f"\n{note}" if note else ""), fontsize=11.5, loc="left")
    ax.legend(handles=[
        Line2D([], [], color=PLASMA[6], lw=2.4, label="Mesocyclone detected by MesoNet v2 (colored by 3–6 km AzShear)"),
        Line2D([], [], color="#8a8a8a", lw=1.4, ls=(0, (2, 1.6)), label="Traced back along the reflectivity cell"),
        Line2D([], [], color="#e00000", lw=4, ls=(0, (2.2, 1.6)), label="Starts/ends at the edge of the area or 12Z–12Z window (likely cut off)"),
        Line2D([], [], color="#2b6cb0", lw=1.0, ls=(0, (6, 4)), label=area_label),
        *([Line2D([], [], marker="X", ls="", color="#1a7f37", ms=7, label="LIFT deployment site (instruments, first start time UTC)")] if dep else []),
        Line2D([], [], marker="o", ls="", color="#333333", ms=3.2, label="Label at track start: supercell+meso, first–last time (UTC)"),
    ], loc="lower right", fontsize=7.5, framealpha=0.92)
    fig.savefig(out, bbox_inches="tight", pad_inches=0.15)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracks", required=True)
    ap.add_argument("--day", required=True)
    ap.add_argument("--area", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--note", default="")
    ap.add_argument("--deployments", default=None, help="JSON list of {instrument, lat, lon, start} (LIFT)")
    ap.add_argument("--area-label", default=None)
    a = ap.parse_args()
    kw = {"area_label": a.area_label} if a.area_label else {}
    draw(pd.read_csv(a.tracks, dtype=str, keep_default_na=False), a.day, Path(a.out), Path(a.area) if a.area else None,
         note=a.note, deployments=json.loads(Path(a.deployments).read_text()) if a.deployments else None, **kw)


if __name__ == "__main__":
    main()
