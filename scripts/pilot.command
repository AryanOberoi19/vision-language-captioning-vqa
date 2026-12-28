#!/bin/zsh
# Pilot on an outside model, Qwen3-VL-2B, in PyTorch and llama.cpp (17_pilot.py), in this Terminal window: downloads the
# weights once (9.6 GB), asks for the password, runs a check on 4 pictures that also estimates the time, then the full run.
# Double-click in Finder, or run: open scripts/pilot.command
# Close other apps, keep the Mac on AC power with the lid open, and leave it alone while it measures.
# Pause: Ctrl+C (finished work is kept). Resume: open this file again.
cd "${0:A:h}/.." || exit 1
PY=/opt/anaconda3/envs/greenvl/bin/python
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
mkdir -p results/pilot
trap : INT  # Ctrl+C reaches Python; this shell keeps waiting until it has saved and exited
setopt pipefail
caffeinate -i -w $$ &  # keeps the Mac awake while this window runs (closing the lid still sleeps it)
LOG=results/pilot/console.log
if ! command -v llama-server >/dev/null && [ ! -x /opt/homebrew/bin/llama-server ]; then
  echo "llama.cpp is not installed yet. Run this once, then open this file again:\n\n  brew install llama.cpp\n"
  exit 1
fi
echo "Pilot, $(date '+%d %b %H:%M'). First the weights."
"$PY" scripts/17_pilot.py --download || exit 1
echo "\a\nEnter your Mac password to start the energy meter."
sudo -v || exit 1
# Resuming a run that has begun skips the check.
[ -s results/pilot/qwen3-vl-2b/energy.jsonl ] || set -- --check-first "$@"
"$PY" scripts/17_pilot.py "$@" 2>&1 | tee -ia $LOG
