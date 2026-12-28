#!/bin/zsh
# Second session of the pilot (pilot.command, 17_pilot.py): everything again with one processor thread in llama.cpp, in its
# own folder, results/pilot/qwen3-vl-2b/one_thread/. Same steps as pilot.command: password, check, full run.
# Double-click in Finder, or run: open scripts/pilot_threads.command
exec "${0:A:h}/pilot.command" --label one_thread --threads 1
