#!/usr/bin/env python3
"""Automated tracks, last step for one day: combine the per-area runs and record the day.

  tracks-auto/<day>.csv         all areas' tracks (ml/predict_day.py output), supercells relabelled A, B, ...
                                by start time across areas; columns as tracks/ plus stage, AzShear, edge flags
  auto/days.json                {day: {status, max_cat, supercells, mesos, ...}} for every processed day;
                                status "tracks", "no_tstm" (no thunder area in the 1300Z outlook; "no_mrgl" before
                                8 Dec 2026, when the area was Marginal+) or "no_supercells"
  auto/areas/<day>.geojson      the analysed (buffered thunder) area

  python ml/auto_merge.py --day 20261205 --work auto-work --pred pred
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track import letters  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--work", default="auto-work", help="ml/auto_area.py output")
    ap.add_argument("--pred", default="pred", help="folder with one sub-folder per area run (predict_day.py output)")
    a = ap.parse_args()
    info = json.loads((Path(a.work) / "outlook.json").read_text())
    if info.get("status") == "no_outlook":
        raise SystemExit(f"{a.day}: no 1300Z Day 1 outlook found; not recording the day (it is retried later)")
    frames = []
    for f in sorted(Path(a.pred).glob(f"*/{a.day}_tracks.csv")):
        txt = f.read_text()
        if txt.count("\n") > 1:
            d = pd.read_csv(io.StringIO(txt), dtype=str, keep_default_na=False)
            d["area"] = f.parent.name
            frames.append(d)
    rec = {"status": info["status"], "max_cat": info.get("max_cat"), "outlook": info.get("source"),
           "buffer_km": info.get("buffer_km"), "areas": info.get("jobs", 0), "mpix": info.get("mpix"),
           "processed_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}
    out = REPO / "tracks-auto" / f"{a.day}.csv"
    if frames:
        tr = pd.concat(frames, ignore_index=True)
        tr["sc_key"] = tr.area + ":" + tr.supercell_id
        order = tr.groupby("sc_key").time_utc.min().sort_values().index
        tr["supercell_id"] = tr.sc_key.map({k: letters(i) for i, k in enumerate(order)})
        tr = tr.drop(columns=["sc_key", "area"])
        # order: A..Z, AA.. (label length, then text); meso ids numerically; then time
        tr["_l"] = tr.supercell_id.str.len(); tr["_m"] = tr.meso_id.astype(int)
        tr = tr.sort_values(["_l", "supercell_id", "_m", "time_utc"]).drop(columns=["_l", "_m"])
        out.parent.mkdir(exist_ok=True)
        tr.to_csv(out, index=False, lineterminator="\n")
        rec.update(status="tracks", supercells=int(tr.supercell_id.nunique()),
                   mesos=int(tr.groupby(["supercell_id", "meso_id"]).ngroups))
    else:
        if out.exists():
            out.unlink()
        if rec["status"] == "ok":
            rec["status"] = "no_supercells"
        rec.update(supercells=0, mesos=0)
    areas = REPO / "auto" / "areas"
    areas.mkdir(parents=True, exist_ok=True)
    if (Path(a.work) / "area.geojson").exists():
        shutil.copy(Path(a.work) / "area.geojson", areas / f"{a.day}.geojson")
    days_p = REPO / "auto" / "days.json"
    days = json.loads(days_p.read_text()) if days_p.exists() else {}
    days[a.day] = rec
    days_p.write_text(json.dumps(dict(sorted(days.items())), indent=1) + "\n")
    print(a.day, json.dumps(rec))


if __name__ == "__main__":
    main()
