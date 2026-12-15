#!/usr/bin/env python3
"""SPC preliminary tornado reports for the automated-track days (AI part of the site).

For each automated day (auto/days.json), downloads SPC's filtered tornado reports for that convective day
(12Z-12Z): https://www.spc.noaa.gov/climo/reports/YYMMDD_rpts_filtered_torn.csv (the unfiltered file if the
filtered one is missing), and keeps them in spc-reports/<day>_torn.csv in one clean form:

  time_utc,lat,lon,location,county,state,comments

Preliminary reports change for a while (late reports, corrections), so days of the last REFRESH_DAYS days are
downloaded again on every run; older days come from the cache. scripts/build_data.py (--tor-reports) pairs
each report with a mesocyclone (time and distance thresholds there) and puts all reports on the map.

  python scripts/spc_reports.py --auto-days auto/days.json --cache spc-reports
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

BASE = "https://www.spc.noaa.gov/climo/reports"
REFRESH_DAYS = 10
COLS = ["time_utc", "lat", "lon", "location", "county", "state", "comments"]


def get(url):
    for attempt in range(4):
        try:
            r = requests.get(url, timeout=60, headers={"User-Agent": "supercell-site build"})
            if r.status_code == 404:
                return None
            r.raise_for_status()
            return r.text
        except Exception:  # noqa: BLE001
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))


def parse(day: str, text: str) -> list[dict]:
    """SPC CSV (Time,F_Scale,Location,County,State,Lat,Lon,Comments; HHMM UTC, 1200-1159) -> rows."""
    rows = []
    d0 = datetime.strptime(day, "%Y%m%d").replace(tzinfo=timezone.utc)
    rd = csv.reader(io.StringIO(text))
    head = None
    for r in rd:
        if not r or not any(x.strip() for x in r):
            continue
        if r[0].strip().lower() == "time":
            head = [h.strip().lower() for h in r]
            continue
        if head is None or len(r) < 7:
            continue
        rec = dict(zip(head, r[:len(head)]))
        if len(r) > len(head):                           # unquoted commas in the comments
            rec["comments"] = ",".join(r[len(head) - 1:])
        try:
            hhmm = int(rec["time"])
            lat, lon = float(rec["lat"]), float(rec["lon"])
        except (KeyError, ValueError):
            continue
        if abs(lat) > 90:                                # old style 3125 -> 31.25
            lat /= 100
        if abs(lon) > 180:
            lon /= 100
        if lon > 0:
            lon = -lon
        t = d0 + timedelta(hours=hhmm // 100, minutes=hhmm % 100)
        if hhmm < 1200:                                  # after 0Z: the next calendar day
            t += timedelta(days=1)
        rows.append({"time_utc": t.strftime("%Y-%m-%dT%H:%M:00+00:00"), "lat": round(lat, 4), "lon": round(lon, 4),
                     "location": rec.get("location", "").strip(), "county": rec.get("county", "").strip(),
                     "state": rec.get("state", "").strip(), "comments": rec.get("comments", "").strip()})
    return sorted(rows, key=lambda x: x["time_utc"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--auto-days", default="auto/days.json")
    ap.add_argument("--cache", default="spc-reports")
    ap.add_argument("--days", nargs="*", default=None, help="instead of --auto-days")
    a = ap.parse_args()
    days = a.days
    if days is None:   # comma-separated day records: auto/days.json,auto/days-backfill.json
        days = sorted({d for f in a.auto_days.split(",") if Path(f).exists() for d in json.loads(Path(f).read_text())})
    cache = Path(a.cache)
    cache.mkdir(parents=True, exist_ok=True)
    today = datetime.now(timezone.utc).date()
    for day in days:
        f = cache / f"{day}_torn.csv"
        age = (today - datetime.strptime(day, "%Y%m%d").date()).days
        if f.exists() and age > REFRESH_DAYS:
            continue
        yy = day[2:]
        text = get(f"{BASE}/{yy}_rpts_filtered_torn.csv") or get(f"{BASE}/{yy}_rpts_torn.csv")
        if text is None:
            print(f"{day}: no SPC tornado report file yet")
            continue
        rows = parse(day, text)
        with open(f, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=COLS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"{day}: {len(rows)} tornado report(s)")


if __name__ == "__main__":
    main()
