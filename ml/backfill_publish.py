#!/usr/bin/env python3
"""Put the backfill's finished days (ml/backfill.py, ~/supercell-backfill/) on the AI part of the website.

Days with tracks in summary.csv that the repository doesn't have yet (or whose tracks changed) go to
  tracks-auto/<day>.csv, auto/areas/<day>.geojson, auto/days-backfill.json   (source "backfill")
in one commit, pushed from a temporary clone (the clone the daily cron uses is left alone); then
.github/workflows/backfill-publish.yml is started, which adds environments, warnings, SPC data and radar loops
and rebuilds the site. Needs GH_TOKEN or ~/.supercell_token (Contents + Actions: write), as the daily run.

ml/backfill.py runs this every PUBLISH_EVERY new days with tracks and at the end; by hand:
  ./ml/backfill.sh --publish-only
"""
from __future__ import annotations

import csv
import filecmp
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from local_daily import REPO, api, log, run, token  # noqa: E402

REGION = "Southeast: SPC 1300Z Marginal-or-higher + 100 km, within 100 km of LA, AR, MS, AL, GA, TN, KY"


LIFT_REGION = "LIFT field case: within {r:g} km of the day's deployment sites"


def publish(out: Path, source: str = "backfill", radius_km: float = 250.0) -> int:
    """Returns the number of days added or updated (0: nothing to do)."""
    if not token():
        log("publish: no GitHub token (~/.supercell_token); skipped")
        return 0
    summ = out / "summary.csv"
    if not summ.exists():
        return 0
    rows = [r for r in csv.DictReader(open(summ)) if r["status"] == "tracks"]
    url = f"https://x-access-token:{__import__('os').environ['GH_TOKEN']}@github.com/{REPO}.git"
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", url, str(td / "r")])
        r = td / "r"
        run(["git", "-C", r, "sparse-checkout", "set", "tracks-auto", "auto"])
        run(["git", "-C", r, "config", "user.name", "supercell-backfill"])
        run(["git", "-C", r, "config", "user.email", "supercell-backfill@users.noreply.github.com"])
        meta_p = r / "auto" / "days-backfill.json"
        meta = json.loads(meta_p.read_text()) if meta_p.exists() else {}
        daily = json.loads((r / "auto" / "days.json").read_text()) if (r / "auto" / "days.json").exists() else {}
        changed = 0
        for row in rows:
            day = row["day"]
            if day in daily:                      # a day of the daily runs is never overwritten
                continue
            src = out / day[:4] / f"{day}_tracks.csv"
            if not src.exists():
                continue
            dst = r / "tracks-auto" / f"{day}.csv"
            new = not dst.exists() or not filecmp.cmp(src, dst, shallow=False)
            rec = {"status": "tracks", "source": source,
                   "region": LIFT_REGION.format(r=radius_km) if source == "lift" else REGION,
                   **({"case": row.get("case")} if source == "lift" else {"min_cat": "MRGL"}),
                   "max_cat": row.get("max_cat") or None, "areas": int(row["areas"] or 0),
                   "mpix": float(row["mpix"] or 0), "supercells": int(row["supercells"] or 0),
                   "mesos": int(row["mesocyclones"] or 0), "processed_utc": row.get("processed_utc")}
            if new or meta.get(day) != rec:
                dst.parent.mkdir(exist_ok=True)
                shutil.copy(src, dst)
                a = out / day[:4] / f"{day}_area.geojson"
                if a.exists():
                    (r / "auto" / "areas").mkdir(parents=True, exist_ok=True)
                    shutil.copy(a, r / "auto" / "areas" / f"{day}.geojson")
                meta[day] = rec
                changed += 1
        if not changed:
            log("publish: nothing new")
            return 0
        meta_p.parent.mkdir(exist_ok=True)
        meta_p.write_text(json.dumps(dict(sorted(meta.items())), indent=1) + "\n")
        run(["git", "-C", r, "add", "-A", "tracks-auto", "auto"])
        run(["git", "-C", r, "commit", "-q", "-m", f"Backfill ({source}): {changed} past automated day(s) (work machine)"])
        for i in range(4):
            if subprocess.run(["git", "-C", r, "push", "-q", "origin", "HEAD:main"], capture_output=True).returncode == 0:
                break
            run(["git", "-C", r, "pull", "-q", "--rebase", "origin", "main"])
        else:
            raise RuntimeError("could not push the backfill days")
    api(f"repos/{REPO}/actions/workflows/backfill-publish.yml/dispatches", "POST", {"ref": "main"})
    log(f"publish: {changed} day(s) sent; GitHub adds environments, warnings, radar loops and rebuilds the site")
    return changed


if __name__ == "__main__":
    lift = "--lift" in sys.argv
    args = [x for x in sys.argv[1:] if x != "--lift"]
    publish(Path(args[0]) if args else Path.home() / ("supercell-lift" if lift else "supercell-backfill"),
            source="lift" if lift else "backfill")
