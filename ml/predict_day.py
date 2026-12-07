#!/usr/bin/env python3
"""Apply the tracking model to a new day (no hand-made tracks): detections -> tracks -> backward tracing.

Uses the settings chosen on the 2022 held-out days for the best model (ml/results/v2c/summary.json:
MesoNet v2 detections, the retuned tracker, backward tracing along the reflectivity cell to 35 dBZ).
Keeps every supercell whose track enters the region (common.REGION_FILE, set with ML_REGION) and writes:

  <out>/<day>_tracks.csv      same layout as tracks/ (supercell_id, meso_id, time_utc, lat, lon, ...),
                              plus stage (det = model detection, back = traced back along the cell)
  <out>/<day>_summary.json    counts, times, settings
  <out>/<day>_map.png         tracks over the day's maximum 3-6 km AzShear, with state lines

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
from common import DX_AZ, LAT0, LAT1, LON0, LON1, ML_DIR, MRMS_LAG_S, REGION_FILE, in_southeast  # noqa: E402
from track import Params, group, link, to_tracks_csv  # noqa: E402

SETTINGS = ML_DIR / "results" / "v2c" / "summary.json"


def settings():
    s = json.loads(SETTINGS.read_text())
    pk = {f.name for f in fields(Params)}
    bk = {f.name for f in fields(BackParams)}
    return Params(**{k: v for k, v in s["settings"]["model"].items() if k in pk}), \
        BackParams(**{k: v for k, v in s["back"].items() if k in bk})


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
        im = ax.imshow(s, extent=[LON0, LON1, LAT0, LAT1], origin="upper", cmap="Greys", vmin=0, vmax=20,
                       alpha=0.7, interpolation="nearest", zorder=1)
        cb = fig.colorbar(im, ax=ax, shrink=0.6, pad=0.01)
        cb.set_label("Day's max 3–6 km AzShear (10⁻³ s⁻¹), ≥ 4 shown")
    g = json.loads((ML_DIR / "static" / "us_states.geojson").read_text())
    region = {f["properties"].get("name") for f in json.loads((ML_DIR / "static" / REGION_FILE).read_text())["features"]}
    for f in g["features"]:
        geo = f["geometry"]
        parts = geo["coordinates"] if geo["type"] == "MultiPolygon" else [geo["coordinates"]]
        inr = f["properties"].get("name") in region
        for p in parts:
            r = np.asarray(p[0])
            ax.plot(r[:, 0], r[:, 1], color="#6b6b6b" if inr else "#b8b8b8", lw=1.0 if inr else 0.6, zorder=2)
    cmap = plt.get_cmap("tab20")
    for k, (sc, gsc) in enumerate(pred.groupby("supercell_id", sort=False)):
        c = cmap(k % 20)
        for _, gm in gsc.groupby("meso_id"):
            gm = gm.sort_values("t")
            d, b = gm[gm.stage == "det"], gm[gm.stage == "back"]
            if len(b):
                bb = pd.concat([b, d.head(1)])
                ax.plot(bb.lon, bb.lat, color=c, lw=1.6, ls=(0, (1.5, 1.5)), zorder=3)
            ax.plot(d.lon, d.lat, color=c, lw=2.2, zorder=4, solid_capstyle="round")
        s0 = gsc.sort_values("t").iloc[0]
        ax.plot(s0.lon, s0.lat, "o", ms=4, color=c, zorder=5)
        ax.annotate(sc, (s0.lon, s0.lat), xytext=(-4, 4), textcoords="offset points", ha="right", fontsize=8,
                    fontweight="bold", color=c, zorder=6)
    ax.set_xlim(lo0, lo1); ax.set_ylim(la0, la1); ax.set_aspect(asp)
    ax.set_xlabel("Longitude"); ax.set_ylabel("Latitude")
    nsc = pred.supercell_id.nunique() if len(pred) else 0
    nm = pred.groupby(["supercell_id", "meso_id"]).ngroups if len(pred) else 0
    ax.set_title(f"{pd.Timestamp(day).strftime('%-d %b %Y')} · automated tracks (MesoNet v2, traced back to 35 dBZ) · "
                 f"{nsc} supercells, {nm} mesos", fontsize=11)
    ax.legend(handles=[Line2D([], [], color="k", lw=2.2, label="Mesocyclone detected by the model"),
                       Line2D([], [], color="k", lw=1.6, ls=(0, (1.5, 1.5)), label="Traced back along the reflectivity cell")],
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
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    p, bp = settings()
    det = pd.read_csv(Path(a.det) / f"{a.day}_detections.csv.gz")
    det = det[det.method == "model"]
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
    csv = to_tracks_csv(pred, MRMS_LAG_S) if len(pred) else "supercell_id,meso_id,time_utc,lat,lon,dissipation,primary_sup\n"
    if len(pred):  # add the stage column (det / back), in the same row order as to_tracks_csv
        st = pred.sort_values(["supercell_id", "meso_id", "t"]).stage.fillna("det").to_list()
        lines = csv.rstrip("\n").split("\n")
        csv = "\n".join([lines[0] + ",stage"] + [ln + "," + s for ln, s in zip(lines[1:], st)]) + "\n"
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
