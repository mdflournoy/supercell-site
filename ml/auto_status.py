#!/usr/bin/env python3
"""Live status of the 12Z automated-track run, for the note in the AI part of the site.

Writes auto-status.json on the repository's "status" branch through the GitHub contents API (gh), so a
status change never touches main or starts a site rebuild. The page reads it from
raw.githubusercontent.com every minute while a run is in progress.

  python ml/auto_status.py --day 20261207 --stage model --message "..." [--area 0=running] [--set key=value]

Stages: outlook, model, publishing, radar, done, failed. Several jobs may write at once; a write that
loses the race is retried on top of the newer file.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import urllib.error
import urllib.request
import time
from datetime import datetime, timezone

REPO = os.environ.get("GITHUB_REPOSITORY", "mdflournoy/supercell-site")
BRANCH = "status"
PATH = "auto-status.json"


API = "https://api.github.com"


def gh(path, method="GET", body=None):
    """GitHub REST call with GH_TOKEN / GITHUB_TOKEN; returns (ok, json-or-error-text)."""
    token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    req = urllib.request.Request(f"{API}/{path}", method=method, data=None if body is None else json.dumps(body).encode(),
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "supercell-site",
                                          **({"Authorization": f"Bearer {token}"} if token else {})})
    try:
        with urllib.request.urlopen(req, timeout=30) as r:
            return True, json.loads(r.read() or b"{}")
    except urllib.error.HTTPError as e:
        return False, f"{e.code} {e.read()[:200]!r}"
    except Exception as e:  # noqa: BLE001
        return False, str(e)


def ensure_branch():
    if gh(f"repos/{REPO}/branches/{BRANCH}")[0]:
        return
    ok, ref = gh(f"repos/{REPO}/git/ref/heads/main")
    if ok:
        gh(f"repos/{REPO}/git/refs", "POST", {"ref": f"refs/heads/{BRANCH}", "sha": ref["object"]["sha"]})


def read():
    """(current record, its blob sha) of auto-status.json, ({}, None) if absent."""
    ok, j = gh(f"repos/{REPO}/contents/{PATH}?ref={BRANCH}")
    if not ok:
        return {}, None
    try:
        return json.loads(base64.b64decode(j["content"]).decode()), j["sha"]
    except Exception:  # noqa: BLE001
        return {}, j.get("sha")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", required=True)
    ap.add_argument("--stage", default=None)
    ap.add_argument("--message", default=None)
    ap.add_argument("--area", action="append", default=[], help="area=state, e.g. 0=running")
    ap.add_argument("--set", action="append", default=[], help="key=value (numbers parsed)")
    ap.add_argument("--new", action="store_true", help="start a fresh record for this day")
    ap.add_argument("--result-from", default=None, help="auto/days.json: sets 'result' to the day's outcome")
    ap.add_argument("--only-if-same-day", action="store_true", help="change nothing unless the record is for --day")
    a = ap.parse_args()
    ensure_branch()
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    run = os.environ.get("GITHUB_RUN_ID") or os.environ.get("STATUS_RUN_ID")
    for attempt in range(6):
        cur, sha = read()
        if a.only_if_same_day and cur.get("day") != a.day:
            print("status: record is for", cur.get("day"), "- left alone")
            return
        if a.new or cur.get("day") != a.day:
            cur = {"day": a.day, "run_id": run, "started": now, "areas": {}}
        cur.setdefault("areas", {})
        cur.update(day=a.day, run_id=run, updated=now,
                   run_url=(os.environ.get("STATUS_RUN_URL") or (f"https://github.com/{REPO}/actions/runs/{run}" if run else None)))
        if a.stage:
            cur["stage"] = a.stage
        if a.message is not None:
            cur["message"] = a.message
        for kv in a.area:
            k, v = kv.split("=", 1)
            cur["areas"][k] = v
        if a.result_from and os.path.exists(a.result_from):
            d = json.load(open(a.result_from)).get(a.day, {})
            cur["result"] = {"tracks": f"{d.get('supercells')} supercells, {d.get('mesos')} mesocyclones",
                             "no_mrgl": "no Marginal-or-greater risk in the outlook",
                             "no_tstm": "no general-thunder area in the outlook",
                             "no_supercells": "no automated mid-level mesocyclones found"}.get(d.get("status"), d.get("status"))
        for kv in a.set:
            k, v = kv.split("=", 1)
            try:
                v = json.loads(v)
            except ValueError:
                pass
            cur[k] = v
        body = {"message": f"status: {a.day} {cur.get('stage')}", "branch": BRANCH,
                "content": base64.b64encode((json.dumps(cur, indent=1) + "\n").encode()).decode()}
        if sha:
            body["sha"] = sha
        ok, err = gh(f"repos/{REPO}/contents/{PATH}", "PUT", body)
        if ok:
            print("status:", json.dumps({k: cur.get(k) for k in ("day", "stage", "message", "areas")}))
            return
        time.sleep(2 + 2 * attempt)
    print("status: could not write (", str(err)[:200], ")")   # never fail the run over the status note


if __name__ == "__main__":
    main()
