#!/bin/zsh
# Steps 7-10 again for the reference model in greenvl/paths.py, unattended (~4.5 h): accuracy of the 12
# configurations, FP32 inference cost, configuration energy, baseline cost, analysis, VizWiz (15_downstream.py).
# Double-click in Finder, or run: open scripts/downstream.command
# Before leaving it: AC power, lid open, other apps closed. Pause: Ctrl+C (the running step saves). Resume: open again.
cd "${0:A:h}/.." || exit 1
PY=/opt/anaconda3/envs/greenvl/bin/python
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
mkdir -p results/downstream
trap : INT  # Ctrl+C reaches Python; this shell keeps waiting until the run has saved and exited
echo "Downstream steps, $(date '+%d %b %H:%M'). Enter your Mac password to start the energy meter."
sudo -v || exit 1
caffeinate -i -w $$ &  # keeps the Mac awake while this window runs (closing the lid still sleeps it)
"$PY" scripts/15_downstream.py "$@" 2>&1 | tee -ia results/downstream/console.log
