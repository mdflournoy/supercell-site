#!/usr/bin/env bash
# Daily automated-track run on the work machine (cron at 12:20 UTC); see ml/local_daily.py and ml/LOCAL_SETUP.md.
# Uses the conda environment "supercell" (ml/environment-local.yml).
set -euo pipefail
cd "$(dirname "$0")/.."
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate supercell
# one run at a time: a run still going (e.g. a long catch-up) makes a new one exit
exec flock -n /tmp/supercell-auto.lock python ml/local_daily.py "$@"
