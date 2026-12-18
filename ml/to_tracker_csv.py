#!/usr/bin/env python3
"""Automated tracks -> the hand-tracking CSV format (the files behind the site's manual tracks, tracks/*.csv),
for loading into the supercell tracker software.

  supercell_id,meso_id,time_utc,lat,lon,dissipation,primary_sup,genesis
  A,1,2024-04-27T19:02:11+00:00,33.95210,-98.91240,,,
  ...
  <blank line>
  Tornadoes
  (none: SPC preliminary reports are not NCEI events)

Only the mesocyclone part of each track is written (MesoNet detections), not the part traced back along the
reflectivity cell; the time step is MRMS's 2 min. dissipation / primary_sup / genesis are left for the tracker.

  python ml/to_tracker_csv.py ~/supercell-lift            # every <day>_tracks.csv under it -> <day>_tracker.csv
  python ml/to_tracker_csv.py 20240427_tracks.csv         # one file
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

COLS = ["supercell_id", "meso_id", "time_utc", "lat", "lon", "dissipation", "primary_sup", "genesis"]


def convert(src: Path) -> Path:
    tr = pd.read_csv(src, dtype=str, keep_default_na=False)
    if "stage" in tr:
        tr = tr[tr.stage != "back"]
    out = pd.DataFrame({"supercell_id": tr.supercell_id, "meso_id": tr.meso_id, "time_utc": tr.time_utc,
                        "lat": tr.lat.astype(float).map(lambda v: f"{v:.5f}"),
                        "lon": tr.lon.astype(float).map(lambda v: f"{v:.5f}"),
                        "dissipation": "", "primary_sup": "", "genesis": ""})
    out["_l"] = out.supercell_id.str.len(); out["_m"] = out.meso_id.astype(int)
    out = out.sort_values(["_l", "supercell_id", "_m", "time_utc"]).drop(columns=["_l", "_m"])
    dst = src.with_name(src.name.replace("_tracks.csv", "_tracker.csv"))
    with open(dst, "w", newline="") as f:
        out[COLS].to_csv(f, index=False, lineterminator="\n")
        f.write("\nTornadoes\n")
    return dst


def main() -> None:
    for arg in sys.argv[1:] or [str(Path.home() / "supercell-lift")]:
        p = Path(arg).expanduser()
        files = sorted(p.rglob("*_tracks.csv")) if p.is_dir() else [p]
        for f in files:
            print(convert(f))


if __name__ == "__main__":
    main()
