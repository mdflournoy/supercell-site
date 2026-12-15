# Daily automated tracks on the work machine

The model part of the 12Z run (MRMS download, MesoNet v2 detection, tracking) runs on a many-core Linux
machine at 12:20 UTC from cron, on all its cores. Its output goes to the repository's `auto-local` branch,
and GitHub (`auto-tracks.yml`, started by the machine) adds the HRRR environments, NWS warnings and radar
loops and publishes the site. GitHub's own scheduled runs (13:20, 14:20 UTC) are backups; they skip a day the
machine is working on. The live note on the AI part of the site shows the machine's progress.

## One-time setup

1. **Network check.** The machine must reach these over HTTPS (a proxy in `HTTPS_PROXY` is fine):
   `noaa-mrms-pds.s3.amazonaws.com` (radar), `www.spc.noaa.gov` (outlooks), `github.com` and
   `api.github.com`. Quick test:

       curl -sI https://noaa-mrms-pds.s3.amazonaws.com/index.html | head -1
       curl -sI https://www.spc.noaa.gov/products/outlook/ | head -1
       curl -sI https://api.github.com | head -1

2. **Code and Python environment** (conda or mamba; CPU-only PyTorch):

       git clone https://github.com/mdflournoy/supercell-site.git ~/supercell-site
       cd ~/supercell-site
       conda env create -f ml/environment-local.yml

3. **GitHub token.** On github.com: Settings > Developer settings > Fine-grained tokens > Generate new token.
   Repository access: only `mdflournoy/supercell-site`. Permissions: **Contents: Read and write** and
   **Actions: Read and write**. Choose the longest expiry you're comfortable with (it must be renewed when it
   expires). Save it on the machine, readable only by you:

       printf '%s' 'github_pat_...' > ~/.supercell_token && chmod 600 ~/.supercell_token

4. **Test run** (does everything except send to GitHub; takes the most recent finished day):

       ./ml/local_daily.sh --dry-run --day 20261206

   It prints how long the frames and the detection took. Dec 6 had 33 supercells, so the end of the log
   should show a few hundred track rows. Its work files are in `~/supercell-auto-work/20261206/`.

5. **Cron.** `crontab -e` and add (if the machine's clock is UTC, `CRON_TZ` changes nothing; if your cron
   ignores `CRON_TZ`, use the local time of 12:20 UTC instead, 6:20 AM CST / 7:20 AM CDT):

       CRON_TZ=UTC
       20 12 * * *  $HOME/supercell-site/ml/local_daily.sh >> $HOME/supercell-auto.log 2>&1

6. Done (9 Dec 2026): the 12:20 UTC GitHub schedule is out of `auto-tracks.yml`; 13:20 and 14:20 stay as
   backups. Tested: Dec 6 (20 M grid points) took 1.6 min to download and 17.6 min to detect on 64 cores
   (`--threads 1`; 16 x 4 threads was ~30 min).

## Options

- `--day YYYYMMDD` redoes one day (it is republished).
- `--cores N` (default: all) and `--threads N` (torch threads per detection process, default 4; the day's
  frames are split over cores/threads processes).
- `--dry-run` runs the model and sends nothing.
- Work files: `~/supercell-auto-work/<day>/` (frames are a few GB per day; days older than a week are
  deleted automatically).
- A run still going when the next starts makes the new one exit (`flock`).

## Past days for hand tracking (ml/backfill.py)

Automated tracks for 2022 (except the 22 MesoNet v2 training days) and all of 2023, over SPC's 1300Z
Marginal-or-higher area + 100 km, kept within 100 km of LA, AR, MS, AL, GA, TN and KY (days whose Marginal
area doesn't touch those states are skipped), as references for the tracking team. Nothing goes to GitHub or the site.

    tmux new -s backfill
    cd ~/supercell-site && git pull
    ./ml/backfill.sh --cores 32 --start 20230331 --end 20230331     # one day first, to check
    ./ml/backfill.sh --cores 32 2>&1 | tee -a logs/backfill.log     # then everything (resumes if stopped)

Output in `~/supercell-backfill/`: `summary.csv` (one row per day), and per year `<day>_map.png`,
`<day>_tracks.csv`, `<day>_area.geojson` for days with tracks. Days are skipped once in `summary.csv`;
`--redo 20230331 ...` runs days again. It has its own lock, so the daily 12:20 UTC run is not blocked.
