#!/usr/bin/env python3
"""The daily automated-track run on a many-core Linux machine (instead of GitHub's runners).

Does the model part of .github/workflows/auto-tracks.yml on this machine, all cores at once, then hands the
tracks to GitHub, which adds the HRRR environments, NWS warnings and radar loops and publishes the site:

  1. picks the finished 12Z-12Z days not yet on the site (yesterday, plus catch-up of the past week, <= 3)
  2. ml/auto_area.py: SPC 1300Z Day 1 general-thunder area + 100 km
  3. per area: ml/build_frames.py (MRMS download), ml/detect.py in --part i/n pieces run side by side,
     --merge, ml/predict_day.py --restrict
  4. packs auto-work/<day> + pred/<day> as auto-<day>.tar.gz on the repository's "auto-local" branch and starts
     auto-tracks.yml with local_day=<day> (publish only)

Run from a clone of the repository, once a day at 12:20 UTC (cron), e.g.:

  CRON_TZ=UTC
  20 12 * * *  cd $HOME/supercell-site && ./ml/local_daily.sh >> $HOME/supercell-auto.log 2>&1

Needs GH_TOKEN (a fine-grained token for this repository with Contents and Actions: read and write) in the
environment or in ~/.supercell_token. Options: --day YYYYMMDD (redo one day), --dry-run (model only, nothing
sent to GitHub), --cores N, --threads N (torch threads per detection process).
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = os.environ.get("GITHUB_REPOSITORY", "mdflournoy/supercell-site")
FIRST_DAY, MAX_DAYS = "20261205", 3
BRANCH = "auto-local"
PY = sys.executable


def log(*a):
    print(datetime.now(timezone.utc).strftime("%H:%M:%SZ"), *a, flush=True)


def token():
    t = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
    f = Path.home() / ".supercell_token"
    if not t and f.exists():
        t = f.read_text().strip()
    if t:
        os.environ["GH_TOKEN"] = t
    return t


def api(path, method="GET", body=None, data=None, ctype=None, host="https://api.github.com"):
    req = urllib.request.Request(path if path.startswith("http") else f"{host}/{path}", method=method,
                                 data=data if data is not None else (None if body is None else json.dumps(body).encode()),
                                 headers={"Accept": "application/vnd.github+json", "User-Agent": "supercell-site",
                                          "Authorization": f"Bearer {os.environ['GH_TOKEN']}",
                                          "Content-Type": ctype or "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        raw = r.read()
        return json.loads(raw) if raw else {}


def status(day, *args):
    subprocess.run([PY, str(ROOT / "ml/auto_status.py"), "--day", day, *args], cwd=ROOT)


def run(cmd, env=None, cwd=None, stream=False):
    """Run a step; with stream=True its output goes to the log as it comes (long steps), else it is kept quiet."""
    if stream:
        p = subprocess.Popen(cmd, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        tail = []
        for line in p.stdout:
            tail = (tail + [line])[-80:]
            if not line.lstrip().startswith(('"', "{", "}", "[", "]")):   # skip the JSON summary at the end
                log("   ", line.rstrip())
        rc = p.wait()
        out, err = "".join(tail), ""
    else:
        r = subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True)
        rc, out, err = r.returncode, r.stdout, r.stderr
    if rc:
        why = f"killed by signal {-rc}" if rc < 0 else f"exit code {rc}"
        raise RuntimeError(f"{' '.join(map(str, cmd[1:2]))} failed ({why})\n--- output ---\n{out[-4000:]}\n"
                           f"--- errors ---\n{err[-6000:]}")
    return out


def pick_days(req, done):
    if req:
        return [req]
    now = datetime.now(timezone.utc)
    ready = (now - timedelta(hours=12, minutes=15)).date() - timedelta(days=1)   # latest day whose 12Z end has passed
    cand = [(ready - timedelta(n)).strftime("%Y%m%d") for n in range(6, -1, -1)]
    return [d for d in cand if d >= FIRST_DAY and d not in done][-MAX_DAYS:]


def detect_area(day, job, work, out, model, cores, threads):
    """Frames, detection in parallel pieces, tracking for one area; returns the pred folder."""
    env = {**os.environ, "ML_BOX": job["box"], "ML_REGION": str(work / job["region"]),
           "OMP_NUM_THREADS": str(threads), "MKL_NUM_THREADS": str(threads)}
    a = out / f"a{job['job']}"
    shutil.rmtree(a, ignore_errors=True)
    (a / "frames").mkdir(parents=True)
    s = f"{day[:4]}-{day[4:6]}-{day[6:]}T12:00"
    e = (datetime.strptime(day, "%Y%m%d") + timedelta(days=1)).strftime("%Y-%m-%dT12:00")
    t0 = time.time()
    run([PY, ROOT / "ml/build_frames.py", "--file", day, "--start", s, "--end", e, "--out", a / "frames",
         "--workers", str(min(48, cores))], env=env, cwd=ROOT, stream=True)
    tar = a / f"{day}.tar"   # not written: the parts read the frames folder directly (--extracted)
    free = shutil.disk_usage(a).free / 1e9
    log(f"{day} area {job['job']}: frames in {(time.time() - t0) / 60:.1f} min; {free:.0f} GB free on disk; detection next")
    t0 = time.time()
    n = max(1, cores // threads)
    parts = a / "parts"
    log(f"{day} area {job['job']}: detection on {n} processes x {threads} threads ...")
    nfr = sum(1 for _ in open(a / "frames" / day / "frames.csv")) - 1
    stop = __import__("threading").Event()

    def progress():   # a line every 2 minutes: frames done over all parts, and an estimate of the time left
        while not stop.wait(120):
            got = 0
            for f in parts.glob(".progress_*"):
                try:
                    got += int(f.read_text() or 0)
                except ValueError:
                    pass
            el = (time.time() - t0) / 60
            left = f", ~{el / got * (nfr - got):.0f} min left" if got else ""
            log(f"{day} area {job['job']}: detection {got}/{nfr} frames ({el:.0f} min{left})")

    __import__("threading").Thread(target=progress, daemon=True).start()
    with cf.ThreadPoolExecutor(n) as ex:
        futs = [ex.submit(run, [PY, ROOT / "ml/detect.py", "--tar", tar, "--extracted", a / "frames" / day,
                                "--model", model, "--out", parts, "--part", f"{i}/{n}", "--threads", str(threads)],
                          env, ROOT) for i in range(n)]
        errs = []
        for k, f in enumerate(cf.as_completed(futs), 1):
            try:
                tail = f.result().strip().splitlines()
                log(f"{day} area {job['job']}: detection part {k}/{n} finished ({(time.time() - t0) / 60:.1f} min)"
                    + (f" -- {tail[-1]}" if tail else ""))
            except Exception as e:  # noqa: BLE001  (reported now, not after the other parts)
                errs.append(e)
                log(f"{day} area {job['job']}: a detection part FAILED:\n{e}")
        stop.set()
        if errs:
            raise errs[0]
    log(f"{day} area {job['job']}: detection on {n} processes x {threads} threads in {(time.time() - t0) / 60:.1f} min")
    run([PY, ROOT / "ml/detect.py", "--tar", tar, "--extracted", a / "frames" / day, "--merge", parts, "--out", a / "det"],
        env=env, cwd=ROOT)
    pred = out / "pred" / f"a{job['job']}"
    run([PY, ROOT / "ml/predict_day.py", "--day", day, "--det", a / "det", "--frames", a / "frames" / day,
         "--out", pred, "--restrict"], env=env, cwd=ROOT)
    return pred


def upload(day, work, pred):
    """auto-<day>.tar.gz (auto-work/<day>, pred/<day>) onto the repository's auto-local branch (packages of the
    past week only), then start auto-tracks.yml with local_day=<day> to publish it."""
    pkg = f"auto-{day}.tar.gz"
    url = f"https://x-access-token:{os.environ['GH_TOKEN']}@github.com/{REPO}.git"
    with tempfile.TemporaryDirectory() as td:
        g = lambda *c: run(["git", "-C", td, *c])   # noqa: E731
        g("init", "-q", "-b", BRANCH)
        g("config", "user.name", "supercell-auto"); g("config", "user.email", "supercell-auto@users.noreply.github.com")
        if subprocess.run(["git", "-C", td, "fetch", "-q", "--depth", "1", url, BRANCH], capture_output=True).returncode == 0:
            g("checkout", "-q", "FETCH_HEAD")
            g("checkout", "-q", "-B", BRANCH)
        with tarfile.open(Path(td) / pkg, "w:gz") as tf:
            tf.add(work, arcname=f"auto-work/{day}")
            tf.add(pred, arcname=f"pred/{day}")
        week = (datetime.strptime(day, "%Y%m%d") - timedelta(days=7)).strftime("%Y%m%d")
        for f in Path(td).glob("auto-*.tar.gz"):
            if f.name[5:13] < week:
                f.unlink()
        (Path(td) / "README.md").write_text("Model output of ml/local_daily.py (the work machine), published by "
                                             "auto-tracks.yml with local_day. Packages of the past week only.\n")
        g("add", "-A")
        g("commit", "-q", "-m", f"auto-local: {day}")
        for i in range(3):   # another run may have pushed meanwhile
            if subprocess.run(["git", "-C", td, "push", "-q", url, f"HEAD:{BRANCH}"], capture_output=True).returncode == 0:
                break
            g("pull", "-q", "--rebase", url, BRANCH)
        else:
            raise RuntimeError("could not push the package to the auto-local branch")
    api(f"repos/{REPO}/actions/workflows/auto-tracks.yml/dispatches", "POST", {"ref": "main", "inputs": {"local_day": day}})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--day", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--cores", type=int, default=os.cpu_count() or 8)
    ap.add_argument("--threads", type=int, default=4, help="torch threads per detection process")
    ap.add_argument("--scratch", default=str(Path.home() / "supercell-auto-work"))
    a = ap.parse_args()
    if not a.dry_run and not token():
        sys.exit("GH_TOKEN not set and ~/.supercell_token missing")
    if a.dry_run:
        os.environ.pop("GH_TOKEN", None)
        os.environ.pop("GITHUB_TOKEN", None)
    os.environ["PYTHONUNBUFFERED"] = "1"
    os.environ["STATUS_RUN_ID"] = f"local-{os.uname().nodename}"
    os.environ["STATUS_RUN_URL"] = ""
    run(["git", "pull", "-q", "--ff-only"], cwd=ROOT)
    done = json.loads((ROOT / "auto/days.json").read_text()) if (ROOT / "auto/days.json").exists() else {}
    days = pick_days(a.day, done)
    log("days:", days or "none to do")
    scratch = Path(a.scratch)
    model = scratch / "mesonet.pt"
    if days and not model.exists():
        scratch.mkdir(parents=True, exist_ok=True)
        log("downloading the model (mesonet.pt, 3.6 MB) ...")
        with urllib.request.urlopen(f"https://github.com/{REPO}/releases/download/ml-model-v1/mesonet.pt", timeout=120) as r:
            tmp = model.with_suffix(".part")
            tmp.write_bytes(r.read())
            tmp.rename(model)
        log("model downloaded")
    week = (datetime.now(timezone.utc) - timedelta(days=8)).strftime("%Y%m%d")
    for old in scratch.glob("20[0-9]*") if scratch.exists() else []:   # frames are a few GB a day
        if old.is_dir() and old.name < week and old.name not in days:
            shutil.rmtree(old, ignore_errors=True)
    for day in days:
        out = scratch / day
        shutil.rmtree(out, ignore_errors=True)
        work = out / "work"
        log(f"{day}: fetching the SPC 1300Z outlook and building the area ...")
        run([PY, ROOT / "ml/auto_area.py", "--day", day, "--out", work], cwd=ROOT)
        log(f"{day}: outlook area done; jobs: {(work / 'jobs.json').read_text() if (work / 'jobs.json').exists() else '[]'}")
        info = json.loads((work / "outlook.json").read_text()) if (work / "outlook.json").exists() else {}
        if info.get("status") not in ("ok", "no_tstm"):
            log(f"{day}: no outlook yet ({info.get('status')}); left for the next run")
            continue
        jobs = json.loads((work / "jobs.json").read_text()) if (work / "jobs.json").exists() else []
        if not a.dry_run:
            status(day, "--new", "--stage", "model", "--message",
                   f"Running MesoNet v2 on {a.cores} cores, {len(jobs)} area{'s' if len(jobs) != 1 else ''} of the 1300Z thunder outlook "
                   f"(highest risk {info.get('max_cat')}, {sum(j['mpix'] for j in jobs):.0f} M grid points)",
                   *sum((["--area", f"{j['job']}=queued"] for j in jobs), []))
        try:
            for j in jobs:
                if not a.dry_run:
                    status(day, "--area", f"{j['job']}=running")
                detect_area(day, j, work, out, model, a.cores, a.threads)
                if not a.dry_run:
                    status(day, "--area", f"{j['job']}=done")
        except Exception as e:  # noqa: BLE001
            log(f"{day}: FAILED\n{e}")
            if not a.dry_run:
                status(day, "--stage", "failed", "--message",
                       "The run on the work machine failed; GitHub's backup run (13:20 or 14:20 UTC) will try the day")
            continue
        for f in sorted((out / "pred").glob("a*/*_tracks.csv")):
            log(f"{day}: {f.parent.name}: {sum(1 for _ in open(f)) - 1} track rows")
        if a.dry_run:
            log(f"{day}: dry run, nothing sent ({out})")
            continue
        status(day, "--stage", "publishing", "--message", "Model finished; GitHub is computing environments and warnings")
        (out / "pred").mkdir(parents=True, exist_ok=True)   # a day with no thunder area has no model output
        upload(day, work, out / "pred")
        log(f"{day}: handed to GitHub for publishing")


if __name__ == "__main__":
    main()
