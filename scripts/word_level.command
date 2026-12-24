#!/bin/zsh
# Word-level test of the captions (16_word_level.py), in this Terminal window: a check on 32 images first, then the
# full run (~2.5 h). No password. Double-click in Finder, or run: open scripts/word_level.command
# AC power, lid open. Pause: Ctrl+C (finished work is kept). Resume: open this file again.
cd "${0:A:h}/.." || exit 1
PY=/opt/anaconda3/envs/greenvl/bin/python
[ -x "$PY" ] || PY=python
export PYTHONUNBUFFERED=1
mkdir -p results/word_level
trap : INT  # Ctrl+C reaches Python; this shell keeps waiting until it has saved and exited
setopt pipefail
caffeinate -i -w $$ &  # keeps the Mac awake while this window runs (closing the lid still sleeps it)
LOG=results/word_level/console.log
echo "Word-level test, $(date '+%d %b %H:%M'). First a check on 32 images."
"$PY" scripts/16_word_level.py --check 2>&1 | tee -ia $LOG || { echo "\nThe check did not pass, so the full run was not started."; exit 1; }
echo "\nFull run, $(date '+%d %b %H:%M')."
"$PY" scripts/16_word_level.py "$@" 2>&1 | tee -ia $LOG
