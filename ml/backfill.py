#!/usr/bin/env python3
"""Automated tracks for past days (2022 except the training days, all of 2023), as references for hand tracking.

Each 12Z-12Z day: SPC's 1300Z Day 1 outlook, Marginal or higher, grown by 100 km, kept only within 100 km of
the Southeast states (LA, AR, MS, AL, GA, TN, KY; ml/static/southeast_states.geojson). Days whose Marginal-or-
higher area doesn't touch those states are listed ("no_mrgl_in_region") and skipped. Then the same model run as the daily automated
tracks (ml/local_daily.py: MRMS frames, MesoNet v2 detection split over the cores, tracking, back-tracing,
edge flags), then for days with tracks:

  <out>/<year>/<day>_map.png      reference map (ml/backfill_map.py)
  <out>/<year>/<day>_tracks.csv   every track point (same columns as the daily automated tracks)
  <out>/<year>/<day>_area.geojson the analysed area
  <out>/summary.csv               one row per day: status, highest risk, supercells, mesocyclones, edge-flagged...

Every PUBLISH_EVERY new days with tracks, and at the end, the finished days go to the AI part of the website
(ml/backfill_publish.py; --no-publish to skip). A day's radar frames are deleted once it is done, so the disk holds only one day at a time. Days already in
summary.csv are skipped (except failed ones, which are retried), so a stopped run picks up where it left off
(re-run a finished day with --redo).

  ./ml/backfill.sh --cores 32                                   (all of it, oldest first)
  ./ml/backfill.sh --cores 32 --start 20230301 --end 20230331   (a part)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_daily import PY, REPO, ROOT, detect_area, log, run  # noqa: E402
from track import letters  # noqa: E402

# MesoNet v2 training days (release ml-model-v1/-v2 train_meta.json); left out. The 3 days held out for tuning
# (20220203, 20220322, 20220415) are included.
TRAIN_DAYS = {"20220101", "20220108", "20220216", "20220217", "20220221", "20220306", "20220315", "20220316",
              "20220405", "20220406", "20220413", "20220430", "20220501", "20220502", "20220503", "20220504",
              "20220512", "20220513", "20220525", "20220526", "20220903", "20220907"}
REGION_KM = 100   # analysed: Marginal+ area + 100 km, within 100 km of LA, AR, MS, AL, GA, TN, KY
PUBLISH_EVERY = 20   # new days with tracks between hand-offs to the website (ml/backfill_publish.py)
LIFT_FILE = Path(__file__).resolve().parent / "static" / "lift_days.json"   # LIFT field-project cases (--lift)
FIELDS = ["day", "case", "status", "max_cat", "areas", "mpix", "supercells", "mesocyclones", "edge_flagged_mesos",
          "first_utc", "last_utc", "minutes", "processed_utc", "note"]


def days_between(a: str, b: str):
    d, e = datetime.strptime(a, "%Y%m%d"), datetime.strptime(b, "%Y%m%d")
    while d <= e:
        yield d.strftime("%Y%m%d")
        d += timedelta(days=1)


def points_area(day: str, pts: list, radius_km: float, work: Path) -> dict:
    """--lift: the analysed area is everything within radius_km of the day's deployment sites; writes what
    ml/auto_area.py would (area.geojson, area_0.geojson, jobs.json, outlook.json) and returns outlook.json."""
    from pyproj import Transformer
    from shapely.geometry import Point, mapping
    from shapely.ops import transform, unary_union
    work.mkdir(parents=True, exist_ok=True)
    fwd = Transformer.from_crs("EPSG:4326", "EPSG:5070", always_xy=True).transform
    inv = Transformer.from_crs("EPSG:5070", "EPSG:4326", always_xy=True).transform
    area = unary_union([transform(fwd, Point(lo, la)).buffer(radius_km * 1000, resolution=32) for la, lo in pts])
    area = transform(inv, area.simplify(2000))
    fc = {"type": "FeatureCollection", "features": [{"type": "Feature", "properties": {"radius_km": radius_km},
                                                     "geometry": mapping(area)}]}
    for f in ("area.geojson", "area_0.geojson"):
        (work / f).write_text(json.dumps(fc))
    lo0, la0, lo1, la1 = area.bounds
    mpix = (la1 - la0) * (lo1 - lo0) / 0.005 ** 2 / 1e6
    (work / "jobs.json").write_text(json.dumps([{"job": 0, "box": f"{la0:.2f},{la1:.2f},{lo0:.2f},{lo1:.2f}",
                                                 "region": "area_0.geojson", "mpix": round(mpix, 1), "parts": 1}]))
    info = {"day": day, "status": "ok", "max_cat": "", "source": f"within {radius_km:g} km of the deployment sites",
            "jobs": 1, "mpix": round(mpix, 1)}
    (work / "outlook.json").write_text(json.dumps(info))
    return info


def merge(day: str, pred: Path) -> pd.DataFrame:
    """All areas' tracks, supercells relabelled A, B, ... by start time (as ml/auto_merge.py)."""
    parts = []
    for f in sorted(pred.glob(f"*/{day}_tracks.csv")):
        d = pd.read_csv(f, dtype=str, keep_default_na=False)
        if len(d):
            d["area"] = f.parent.name
            parts.append(d)
    if not parts:
        return pd.DataFrame()
    tr = pd.concat(parts, ignore_index=True)
    tr["sc_key"] = tr.area + ":" + tr.supercell_id
    order = tr.groupby("sc_key").time_utc.min().sort_values().index
    tr["supercell_id"] = tr.sc_key.map({k: letters(i) for i, k in enumerate(order)})
    tr["_l"] = tr.supercell_id.str.len(); tr["_m"] = tr.meso_id.astype(int)
    tr = tr.sort_values(["_l", "supercell_id", "_m", "time_utc"]).drop(columns=["sc_key", "area", "_l", "_m"])
    return tr.reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="20220101")
    ap.add_argument("--end", default="20231231")
    ap.add_argument("--cores", type=int, default=32)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default=str(Path.home() / "supercell-backfill"))
    ap.add_argument("--scratch", default=str(Path.home() / "supercell-backfill-work"))
    ap.add_argument("--redo", nargs="*", default=[], help="days to run again even if in summary.csv")
    ap.add_argument("--no-publish", action="store_true", help="don't put finished days on the website")
    ap.add_argument("--lift", action="store_true", help="the LIFT cases (ml/static/lift_days.json): area within "
                    "--radius-km of each day's deployment sites, output in ~/supercell-lift, each day published when done")
    ap.add_argument("--radius-km", type=float, default=250.0)
    a = ap.parse_args()
    lift = json.loads(LIFT_FILE.read_text()) if a.lift else None
    if a.lift:
        if a.out == str(Path.home() / "supercell-backfill"):
            a.out = str(Path.home() / "supercell-lift")
        if a.scratch == str(Path.home() / "supercell-backfill-work"):
            a.scratch = str(Path.home() / "supercell-lift-work")
    os.environ["PYTHONUNBUFFERED"] = "1"
    out, scratch = Path(a.out), Path(a.scratch)
    out.mkdir(parents=True, exist_ok=True)
    scratch.mkdir(parents=True, exist_ok=True)
    summ = out / "summary.csv"
    done = set()
    if summ.exists():
        done = {r["day"] for r in csv.DictReader(open(summ)) if r["status"] != "failed"} - set(a.redo)   # failed days: retried
    model = scratch / "mesonet.pt"
    if not model.exists():
        log("downloading the model (mesonet.pt) ...")
        with urllib.request.urlopen(f"https://github.com/{REPO}/releases/download/ml-model-v1/mesonet.pt", timeout=120) as r:
            model.with_suffix(".part").write_bytes(r.read())
        model.with_suffix(".part").rename(model)
    if lift:
        todo = [d for d in lift if d not in done and (a.start <= d <= a.end or (a.start, a.end) == ("20220101", "20231231"))]
    else:
        todo = [d for d in days_between(a.start, a.end) if d not in TRAIN_DAYS and d not in done]
    log(f"{len(todo)} days to do ({'LIFT cases' if lift else f'{a.start}-{a.end}, training days left out'}, {len(done)} already done); "
        f"{a.cores} cores x {a.threads} thread(s)")
    t_all = time.time()
    since_pub = 0

    def publish():
        if a.no_publish:
            return
        try:
            from backfill_publish import publish as _pub
            _pub(out, source="lift" if a.lift else "backfill", radius_km=a.radius_km)
        except Exception as e:  # noqa: BLE001   the website hand-off never stops the batch
            log(f"publish failed (the batch goes on; try ./ml/backfill.sh --publish-only later):\n{e}")

    for k, day in enumerate(todo, 1):
        t0 = time.time()
        wd = scratch / day
        shutil.rmtree(wd, ignore_errors=True)
        work = wd / "work"
        rec = {"day": day, "processed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}
        if lift:
            rec["case"] = lift[day]["label"]
        try:
            if lift:
                pts = [(x["lat"], x["lon"]) for x in lift[day]["deployments"] if "lat" in x]
                info = points_area(day, pts, a.radius_km, work)
            else:
                run([PY, ROOT / "ml/auto_area.py", "--day", day, "--out", work, "--min-cat", "MRGL",
                     "--region", ROOT / "ml/static/southeast_states.geojson", "--region-km", str(REGION_KM)], cwd=ROOT)
                info = json.loads((work / "outlook.json").read_text())
            jobs = json.loads((work / "jobs.json").read_text()) if (work / "jobs.json").exists() else []
            rec.update(max_cat=info.get("max_cat") or "", areas=len(jobs), mpix=round(sum(j["mpix"] for j in jobs), 1))
            if info.get("status") != "ok" or not jobs:
                rec["status"] = info.get("status", "no_outlook")
            else:
                log(f"{day} ({k}/{len(todo)}): {len(jobs)} area(s), {rec['mpix']} M grid points, highest risk {rec['max_cat']}")
                for j in jobs:
                    detect_area(day, j, work, wd, model, a.cores, a.threads)
                tr = merge(day, wd / "pred")
                if len(tr):
                    yd = out / day[:4]
                    yd.mkdir(exist_ok=True)
                    tr.to_csv(yd / f"{day}_tracks.csv", index=False, lineterminator="\n")
                    if lift:   # also in the hand-tracking format, for the tracker software
                        from to_tracker_csv import convert
                        convert(yd / f"{day}_tracks.csv")
                    shutil.copy(work / "area.geojson", yd / f"{day}_area.geojson")
                    mapargs = []
                    if lift:
                        (wd / "deploy.json").write_text(json.dumps(lift[day]["deployments"]))
                        mapargs = ["--deployments", wd / "deploy.json", "--note", lift[day]["label"],
                                   "--area-label", f"Analyzed: within {a.radius_km:g} km of the day's LIFT deployment sites"]
                    run([PY, ROOT / "ml/backfill_map.py", "--tracks", yd / f"{day}_tracks.csv", "--day", day,
                         "--area", yd / f"{day}_area.geojson", "--out", yd / f"{day}_map.png", *mapargs], cwd=ROOT)
                    edge = tr[(tr.edge_start != "") | (tr.edge_end != "")].groupby(["supercell_id", "meso_id"]).ngroups
                    rec.update(status="tracks", supercells=tr.supercell_id.nunique(),
                               mesocyclones=tr.groupby(["supercell_id", "meso_id"]).ngroups, edge_flagged_mesos=edge,
                               first_utc=tr.time_utc.min()[:16], last_utc=tr.time_utc.max()[:16])
                else:
                    rec.update(status="no_supercells", supercells=0, mesocyclones=0)
        except Exception as e:  # noqa: BLE001   a bad day is listed, not fatal; --redo it later
            rec.update(status="failed", note=str(e).strip().splitlines()[0][:200] if str(e).strip() else repr(e))
            log(f"{day}: FAILED\n{e}")
        rec["minutes"] = round((time.time() - t0) / 60, 1)
        shutil.rmtree(wd, ignore_errors=True)        # radar frames: a few GB per day
        rows = [r for r in csv.DictReader(open(summ))] if summ.exists() else []
        rows = [r for r in rows if r["day"] != day] + [{f: rec.get(f, "") for f in FIELDS}]
        with open(summ, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(sorted(rows, key=lambda r: r["day"]))
        if rec["status"] == "tracks":
            since_pub += 1
            if since_pub >= (1 if a.lift else PUBLISH_EVERY):   # LIFT: each day as soon as it's done
                publish()
                since_pub = 0
        el = (time.time() - t_all) / 3600
        log(f"{day}: {rec['status']}"
            + (f", {rec.get('supercells')} supercells, {rec.get('mesocyclones')} mesocyclones" if rec["status"] == "tracks" else "")
            + f" ({rec['minutes']} min) · {k}/{len(todo)} done, {el:.1f} h so far, ~{el / k * (len(todo) - k):.0f} h left")
    publish()   # the rest


if __name__ == "__main__":
    main()
