#!/bin/zsh
# Learning-rate cooldown after the reference run: epochs 4 and 5 with the rate falling from 1e-3 to 0, as a separate
# run branched from the reference run's epoch 3 (which is not changed). One epoch per start, then scored on Karpathy val.
# Double-click in Finder, or run: open scripts/cooldown.command
# Pause: Ctrl+C (the run saves at the current step). Resume: open this file again.
cd "${0:A:h}/.." || exit 1
PY=/opt/anaconda3/envs/greenvl/bin/python
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
mkdir -p results/reference
trap : INT  # Ctrl+C reaches Python; this shell keeps waiting until the run has saved and exited
echo "Cooldown run, $(date '+%d %b %H:%M'). Enter your Mac password to start the energy meter."
sudo -v || exit 1
caffeinate -i -w $$ &  # keeps the Mac awake while this window runs (closing the lid still sleeps it)
"$PY" scripts/07_reference_run.py --cooldown-to 5 "$@" 2>&1 | tee -ia results/reference/console.log
