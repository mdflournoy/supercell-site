#!/usr/bin/env python3
"""Apply the tracking model to a new day (no hand-made tracks): detections -> tracks -> backward tracing.

Uses the settings chosen on the 2022 held-out days for the best model (ml/results/v2c/summary.json:
MesoNet v2 detections, the retuned tracker, backward tracing along the reflectivity cell to 35 dBZ).
Keeps every supercell whose track enters the region (common.REGION_FILE, set with ML_REGION) and writes:

  <out>/<day>_tracks.csv      same layout as tracks/ (supercell_id, meso_id, time_utc, lat, lon, ...),
                              plus stage (det = model detection, back = traced back along the cell)
  <out>/<day>_summary.json    counts, times, settings
  <out>/<day>_map.png         tracks colored by mid-level (3-6 km) AzShear (peak within 2 km, as on the website),
                              traced-back parts dashed gray, over the day's maximum 3-6 km AzShear

  ML_BOX=25.5,41,-107,-88.5 ML_REGION=splains_states.geojson \\
    python ml/predict_day.py --day 20261205 --det det --frames work-detect/20261205 --out pred
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from backtrack import BackParams, RefFrames, extend  # noqa: E402
from common import DX_AZ, LAT0, LAT1, LON0, LON1, ML_DIR, MRMS_LAG_S, REGION_FILE, in_southeast, latlon_to_rc  # noqa: E402
from track import Params, group, link, to_tracks_csv  # noqa: E402

SETTINGS = ML_DIR / "results" / "v2c" / "summary.json"


def settings():
    s = json.loads(SETTINGS.read_text())
    pk = {f.name for f in fields(Params)}
    bk = {f.name for f in fields(BackParams)}
    return Params(**{k: v for k, v in s["settings"]["model"].items() if k in pk}), \
        BackParams(**{k: v for k, v in s["back"].items() if k in bk})


AZ_RADIUS_KM = 2.0   # as scripts/azshear.py (website)
AZ_MAX = 15.0        # top of the website's color scale (10^-3 s^-1)
PLASMA = ["#0d0887", "#41049d", "#6a00a8", "#8f0da4", "#b12a90", "#cc4778", "#e16462", "#f2844b", "#fca636", "#fcce25", "#f0f921"]


def add_azshear(pred: pd.DataFrame, frames_dir: Path) -> pd.DataFrame:
    """Peak 0-2 and 3-6 km AzShear (10^-3 s^-1) within AZ_RADIUS_KM of each point, from the frame at its time."""
    fr = pd.read_csv(frames_dir / "frames.csv")
    names = dict(zip(fr.t.astype(float), fr.name))
    ft = np.sort(fr.t.astype(float).to_numpy())
    out = {"azshear_0_2km": np.full(len(pred), np.nan), "azshear_3_6km": np.full(len(pred), np.nan)}
    pred = pred.reset_index(drop=True)
    for t, idx in pred.groupby(pred.t.astype(float)).groups.items():
        k = int(np.argmin(np.abs(ft - t)))
        if abs(ft[k] - t) > 90:
            continue
        with np.load(frames_dir / "frames" / f"{names[ft[k]]}.npz") as d:
            grids = {"azshear_0_2km": d["az02"], "azshear_3_6km": d["az36"]}
        for i in idx:
            la, lo = float(pred.lat[i]), float(pred.lon[i])
            r, c = latlon_to_rc(la, lo)
            dr = AZ_RADIUS_KM / 111.2 / DX_AZ
            dc = AZ_RADIUS_KM / (111.2 * np.cos(np.radians(la))) / DX_AZ
            r0, r1 = int(np.floor(r - dr)), int(np.ceil(r + dr)) + 1
            c0, c1 = int(np.floor(c - dc)), int(np.ceil(c + dc)) + 1
            jj, ii = np.mgrid[r0:r1, c0:c1]
            inside = (((jj - r) / dr) ** 2 + ((ii - c) / dc) ** 2 <= 1)
            for col, g in grids.items():
                ok = inside & (jj >= 0) & (jj < g.shape[0]) & (ii >= 0) & (ii < g.shape[1])
                v = g[jj[ok], ii[ok]]
                v = v[v != -128]
                if v.size:
                    out[col][i] = float(v.max())
    return pred.assign(**out)


EDGE_KM = 10.0   # a meso whose first/last point is this close to the area's edge is flagged
EDGE_S = 600.0   # ... or this close to the start/end of the analysis window (12Z)


def edge_flags(pred: pd.DataFrame, times: np.ndarray, edge_km: float = EDGE_KM, clipped=frozenset()) -> pd.DataFrame:
    """edge_start / edge_end per meso: "area" (first/last point within edge_km of the region's boundary),
    "time" (within EDGE_S of the window start/end) or "" -- its start/end is then likely cut off."""
    import json as _json
    from pyproj import Transformer
    from shapely.geometry import Point, shape
    from shapely.ops import transform, unary_union
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform
    g = _json.loads((ML_DIR / "static" / REGION_FILE).read_text())
    edge = transform(fwd, unary_union([shape(f["geometry"]) for f in g["features"]])).boundary
    t0, t1 = float(np.min(times)), float(np.max(times))
    es, ee = pd.Series("", index=pred.index), pd.Series("", index=pred.index)
    for key, gm in pred.groupby(["supercell_id", "meso_id"]):
        gm = gm.sort_values("t")
        for k, (row, ser, cmp) in enumerate(((gm.iloc[0], es, lambda t: t - t0 <= EDGE_S),
                                             (gm.iloc[-1], ee, lambda t: t1 - t <= EDGE_S))):
            why = []
            if (k == 0 and tuple(key) in clipped) or edge.distance(Point(fwd(float(row.lon), float(row.lat)))) <= edge_km * 1000:
                why.append("area")
            if cmp(float(row.t)):
                why.append("time")
            ser[gm.index] = "+".join(why)
    return pred.assign(edge_start=es, edge_end=ee)


def az_color(v):
    from matplotlib.colors import LinearSegmentedColormap
    cm = LinearSegmentedColormap.from_list("plasma_site", PLASMA)
    return cm(np.clip(np.nan_to_num(v, nan=0.0) / AZ_MAX, 0, 1))


def max_azshear(frames_dir: Path) -> np.ndarray | None:
    out = None
    for f in sorted((frames_dir / "frames").glob("*.npz")):
        with np.load(f) as d:
            a = d["az36"]
        out = a.copy() if out is None else np.maximum(out, a)
    return out


def draw_map(pred: pd.DataFrame, swath: np.ndarray | None, day: str, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    if len(pred):
        la0, la1 = pred.lat.min() - 1.0, pred.lat.max() + 1.0
        lo0, lo1 = pred.lon.min() - 1.2, pred.lon.max() + 1.2
    else:
        la0, la1, lo0, lo1 = LAT0, LAT1, LON0, LON1
    asp = 1 / np.cos(np.radians((la0 + la1) / 2))
    w = 13.0
    fig, ax = plt.subplots(figsize=(w, w * (la1 - la0) * asp / (lo1 - lo0) + 0.8), dpi=150)
    if swath is not None:
        s = np.where(swath == -128, np.nan, swath.astype(np.float32))  # 10^-3 s^-1
        s = np.where(s >= 4, s, np.nan)
        ax.imshow(s, extent=[LON0, LON1, LAT0, LAT1], origin="upper", cmap="Greys", vmin=0, vmax=25,
                  alpha=0.45, interpolation="nearest", zorder=1)
    g = json.loads((ML_DIR / "static" / "us_states.geojson").read_text())
    region = {f["properties"].get("name") for f in json.loads((ML_DIR / "static" / REGION_FILE).read_text())["features"]}
    for f in g["features"]:
        geo = f["geometry"]
        parts = geo["coordinates"] if geo["type"] == "MultiPolygon" else [geo["coordinates"]]
        inr = f["properties"].get("name") in region
        for p in parts:
            r = np.asarray(p[0])
            ax.plot(r[:, 0], r[:, 1], color="#6b6b6b" if inr else "#b8b8b8", lw=1.0 if inr else 0.6, zorder=2)
    try:  # the analyzed area (automated runs), dashed
        from shapely.geometry import shape as _shape
        for f in json.loads((ML_DIR / "static" / REGION_FILE).read_text())["features"]:
            gg = _shape(f["geometry"])
            for poly in (gg.geoms if hasattr(gg, "geoms") else [gg]):
                if poly.geom_type == "Polygon":
                    xx, yy = poly.exterior.xy
                    ax.plot(xx, yy, color="#2b6cb0", lw=1.0, ls=(0, (6, 4)), zorder=2.5)
    except Exception:  # noqa: BLE001
        pass
    from matplotlib.collections import LineCollection
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    for sc, gsc in pred.groupby("supercell_id", sort=False):
        for _, gm in gsc.groupby("meso_id"):
            gm = gm.sort_values("t")
            d, b = gm[gm.stage == "det"], gm[gm.stage == "back"]
            if len(b):
                bb = pd.concat([b, d.head(1)])
                ax.plot(bb.lon, bb.lat, color="#8a8a8a", lw=1.4, ls=(0, (2, 1.6)), zorder=3)
            if "edge_start" in gm and ((gm.edge_start != "") | (gm.edge_end != "")).any():   # start/end likely cut off
                ax.plot(gm.lon, gm.lat, color="#d62728", lw=6.5, alpha=0.55, solid_capstyle="round", zorder=3.5)
            if len(d) >= 2:
                xy = d[["lon", "lat"]].to_numpy()
                v = d["azshear_3_6km"].to_numpy(float)
                seg = np.stack([xy[:-1], xy[1:]], 1)
                vs = np.nanmean(np.stack([v[:-1], v[1:]]), 0)          # each segment: mean of its two ends
                ax.add_collection(LineCollection(seg, colors=az_color(vs), linewidths=2.6, capstyle="round", zorder=4))
        s0 = gsc.sort_values("t").iloc[0]
        ax.plot(s0.lon, s0.lat, "o", ms=3.5, color="#555555", zorder=5)
        ax.annotate(sc, (s0.lon, s0.lat), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=7.5,
                    fontweight="bold", color="#333333", zorder=6)
    sm = plt.cm.ScalarMappable(cmap=LinearSegmentedColormap.from_list("plasma_site", PLASMA), norm=Normalize(0, AZ_MAX))
    cb2 = fig.colorbar(sm, ax=ax, shrink=0.6, pad=0.01)
    cb2.set_label("Track: peak 3–6 km AzShear within 2 km (10⁻³ s⁻¹; ≥ 15 at top color)")
    ax.set_xlim(lo0, lo1); ax.set_ylim(la0, la1); ax.set_aspect(asp)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    nsc = pred.supercell_id.nunique() if len(pred) else 0
    nm = pred.groupby(["supercell_id", "meso_id"]).ngroups if len(pred) else 0
    ax.set_title(f"{pd.Timestamp(day).strftime('%-d %b %Y')} · automated tracks (MesoNet v2, traced back to 35 dBZ) · "
                 f"{nsc} supercells, {nm} mesos", fontsize=11)
    ax.legend(handles=[Line2D([], [], color=PLASMA[6], lw=2.6, label="Mesocyclone detected by the model (colored by 3–6 km AzShear)"),
                       Line2D([], [], color="#8a8a8a", lw=1.4, ls=(0, (2, 1.6)), label="Traced back along the reflectivity cell"),
                       Line2D([], [], color="#d62728", lw=6, alpha=0.55, label="Start or end at the edge of the analyzed area/time (likely cut off)"),
                       Line2D([], [], color="#bdbdbd", lw=6, alpha=0.6, label="Background: day's max 3–6 km AzShear")],
              loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--det", required=True, help="folder with <day>_detections.csv.gz and <day>_frames.csv")
    ap.add_argument("--frames", required=True, help="extracted frames folder of the day (for backward tracing)")
    ap.add_argument("--out", default="pred")
    ap.add_argument("--restrict", action="store_true", help="drop detections outside the region (automated daily runs)")
    ap.add_argument("--edge-km", type=float, default=EDGE_KM)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    p, bp = settings()
    det = pd.read_csv(Path(a.det) / f"{a.day}_detections.csv.gz")
    det = det[det.method == "model"]
    if a.restrict and len(det):
        det = det[in_southeast(det.lat.to_numpy(), det.lon.to_numpy())]
    times = np.sort(pd.read_csv(Path(a.det) / f"{a.day}_frames.csv").t.unique())
    tracks = link(det, times, p)
    pred = group(tracks, p) if tracks else pd.DataFrame(columns=["supercell_id", "meso_id", "t", "lat", "lon", "score", "tid", "time_utc"])
    n_all = pred.supercell_id.nunique() if len(pred) else 0
    if len(pred):
        inr = in_southeast(pred.lat.to_numpy(), pred.lon.to_numpy())
        keep = pred.assign(inr=inr).groupby("supercell_id").inr.any()
        pred = pred[pred.supercell_id.isin(keep[keep].index)]
    # relabel supercells A, B, ... in order of first detection, as the tracker does
    if len(pred):
        order = pred.groupby("supercell_id").t.min().sort_values().index
        from track import letters
        pred = pred.assign(supercell_id=pred.supercell_id.map({s: letters(i) for i, s in enumerate(order)}))
    pred = extend(pred, RefFrames(Path(a.frames)), bp)
    clipped = set()
    if a.restrict and len(pred):  # tracing back stops at the area's edge too; such starts are flagged
        out_back = (pred.stage == "back") & ~in_southeast(pred.lat.to_numpy(), pred.lon.to_numpy())
        clipped = set(map(tuple, pred.loc[out_back, ["supercell_id", "meso_id"]].to_numpy().tolist()))
        pred = pred[~out_back].reset_index(drop=True)
    if len(pred):
        pred = add_azshear(pred, Path(a.frames))
        pred = edge_flags(pred, times, a.edge_km, clipped)
    csv = to_tracks_csv(pred, MRMS_LAG_S) if len(pred) else "supercell_id,meso_id,time_utc,lat,lon,dissipation,primary_sup\n"
    if len(pred):  # add stage (det / back) and AzShear columns, in the same row order as to_tracks_csv
        srt = pred.sort_values(["supercell_id", "meso_id", "t"])
        fmt = lambda v: "" if pd.isna(v) else str(int(v))  # noqa: E731
        extra = [f"{st},{fmt(a02)},{fmt(a36)},{e0},{e1}" for st, a02, a36, e0, e1 in
                 zip(srt.stage.fillna("det"), srt.azshear_0_2km, srt.azshear_3_6km, srt.edge_start, srt.edge_end)]
        lines = csv.rstrip("\n").split("\n")
        csv = "\n".join([lines[0] + ",stage,azshear_0_2km,azshear_3_6km,edge_start,edge_end"]
                         + [ln + "," + x for ln, x in zip(lines[1:], extra)]) + "\n"
    (out / f"{a.day}_tracks.csv").write_text(csv)
    summ = {"day": a.day, "region": REGION_FILE, "box": [LAT0, LAT1, LON0, LON1], "frames": int(len(times)),
            "window_utc": [pd.Timestamp(times[0], unit="s", tz="UTC").isoformat(), pd.Timestamp(times[-1], unit="s", tz="UTC").isoformat()] if len(times) else None,
            "supercells": int(pred.supercell_id.nunique()) if len(pred) else 0,
            "mesos": int(pred.groupby(["supercell_id", "meso_id"]).ngroups) if len(pred) else 0,
            "supercells_before_region_filter": int(n_all),
            "time_shift_s": MRMS_LAG_S, "tracker": p.__dict__, "back": bp.__dict__}
    if len(pred):
        per = []
        for sc, g in pred.groupby("supercell_id"):
            d = g[g.stage == "det"]
            per.append({"sc": sc, "mesos": int(g.meso_id.nunique()),
                        "start_utc": pd.Timestamp(g.t.min() - MRMS_LAG_S, unit="s", tz="UTC").strftime("%H:%MZ"),
                        "end_utc": pd.Timestamp(g.t.max() - MRMS_LAG_S, unit="s", tz="UTC").strftime("%H:%MZ"),
                        "traced_back_min": int(round((d.t.min() - g.t.min()) / 60)),
                        "start": [round(float(g.sort_values("t").lat.iloc[0]), 2), round(float(g.sort_values("t").lon.iloc[0]), 2)],
                        "end": [round(float(g.sort_values("t").lat.iloc[-1]), 2), round(float(g.sort_values("t").lon.iloc[-1]), 2)],
                        "peak_score": round(float(d.score.max()), 2) if len(d) else None})
        summ["by_supercell"] = sorted(per, key=lambda r: r["start_utc"])
    (out / f"{a.day}_summary.json").write_text(json.dumps(summ, indent=1))
    draw_map(pred, max_azshear(Path(a.frames)), a.day, out / f"{a.day}_map.png")
    print(json.dumps({k: v for k, v in summ.items() if k != "by_supercell"}, indent=1))


if __name__ == "__main__":
    main()
