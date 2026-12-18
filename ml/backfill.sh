#!/usr/bin/env bash
# Automated tracks for past days (ml/backfill.py) on the work machine; same environment as ml/local_daily.sh.
# Runs the Python of the conda environment "supercell-site" (ml/environment-local.yml) directly, so it works
# from cron and from any shell, with or without an environment active. To point it elsewhere:
#   echo /path/to/env/bin/python > ~/.supercell_python      (or set SUPERCELL_PYTHON)
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_NAME="${SUPERCELL_ENV:-supercell-site}"
PY="${SUPERCELL_PYTHON:-}"
[ -z "$PY" ] && [ -s "$HOME/.supercell_python" ] && PY="$(head -1 "$HOME/.supercell_python")"
if [ -z "$PY" ] && [ "$(basename "${CONDA_PREFIX:-}")" = "$ENV_NAME" ]; then PY="$CONDA_PREFIX/bin/python"; fi
if [ -z "$PY" ]; then
  for c in "$HOME"/.conda/envs/"$ENV_NAME" "$HOME"/.conda/envs/*/envs/"$ENV_NAME" \
           "$HOME"/{miniconda3,anaconda3,miniforge3,mambaforge}/envs/"$ENV_NAME"; do
    if [ -x "$c/bin/python" ]; then PY="$c/bin/python"; break; fi
  done
fi
if [ -z "$PY" ] || [ ! -x "$PY" ]; then
  echo "can't find the $ENV_NAME environment's python; put its path in ~/.supercell_python" >&2
  exit 1
fi
# the environment's own libraries (eccodes for pygrib) and tools first
export PATH="$(dirname "$PY"):$PATH"
# what "conda activate" would set: PROJ's database (pyproj) from this environment,
# not from whatever environment the calling shell has active
ENVDIR="$(dirname "$(dirname "$PY")")"
if [ -d "$ENVDIR/share/proj" ]; then export PROJ_DATA="$ENVDIR/share/proj" PROJ_LIB="$ENVDIR/share/proj"; else unset PROJ_DATA PROJ_LIB; fi
unset PYTHONPATH PYTHONHOME
# --publish-only: hand the finished days to the website now (works while a batch is running)
if [ "${1:-}" = "--publish-only" ]; then shift; exec "$PY" ml/backfill_publish.py "$@"; fi   # [--lift] [folder]
# one backfill at a time (its own lock: the daily run is not blocked)
LOCK=/tmp/supercell-backfill.lock
case " $* " in *" --lift "*) LOCK=/tmp/supercell-lift.lock ;; esac   # the LIFT batch can run beside the other
exec flock -n "$LOCK" "$PY" ml/backfill.py "$@"
