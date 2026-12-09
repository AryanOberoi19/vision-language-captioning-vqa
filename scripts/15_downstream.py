#!/usr/bin/env python3
"""Steps 7-10 again, for the reference model in greenvl/paths.py, in one unattended session (agreed with Aryan,
10 Dec 2026, after switching to the 5-epoch cooldown model). Password once, then about 4.5 h with the Mac idle.

    open scripts/downstream.command               # Terminal window: password once; Mac on AC power, lid open
    python scripts/15_downstream.py --dry-run     # checks and the plan; nothing runs
    scripts/downstream.command --steps analysis vizwiz    # selected steps only (from Terminal in Implementation/)

Steps, in this order; every script skips the work it has already finished, so opening the launcher again resumes:
  accuracy       09_evaluate_variants.py   the 12 configurations on Karpathy test, FP32 included   (~40 min)
  inference      08_measure_inference.py   FP32 cost per caption and answer, batch 1, 5 repetitions  (~25 min)
  energy         10_measure_variants.py    cost of the 12 configurations, batch 1, 3 repetitions     (~1 h 50 min)
  baseline       13_baseline.py            Show and Tell cost next to the new FP32 reference, 3 rep. (~20 min)
  analysis       11_analysis.py            frontiers, RQ2, RQ3, attribution maps, batch check       (~45-60 min)
  analysis_incl  11_analysis.py --parts frontier --energy-basis incl (frontiers incl. idle)     (~5 min)
  vizwiz         12_vizwiz.py              FP32 and the step-10 frontier configurations, VizWiz val (~25 min)
The cost steps (inference, energy, baseline) need live CPU and DRAM counters: one powermetrics keeper, started here
with the password, serves every step (as in 07_reference_run.py). A failed step is reported and the steps that need
its output are skipped; the others still run. Ctrl+C pauses: the running step saves and this script stops.

Outputs go to the reference model's own folders (results/<step>/<run>/<checkpoint>/); the 3-epoch model's results
(coco_ViT-L-14_lora8_lr1e-3_s0/epoch_02) are not touched. The baseline's earlier cost windows (next to the 3-epoch
model) are kept as energy_ref_<run>_<checkpoint>.jsonl by 13_baseline.py. Status: results/downstream/<run>_<ckpt>.json.
Not here: the Colab T4 measurement (colab/) and the paper.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from greenvl import paths  # noqa: E402
from greenvl.energy import KEEPER_ENV, EnergyMeter  # noqa: E402
from greenvl.lock import RunLock  # noqa: E402
from greenvl.precision import PRECISIONS, feature_name  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent
RUN, CHECKPOINT = paths.REFERENCE_RUN, paths.REFERENCE_CHECKPOINT
STEM = Path(CHECKPOINT).stem
OUT = paths.RESULTS / "downstream"
PAUSED = 130
# name: (script, extra arguments, steps whose output it needs, minutes, measures energy)
STEPS = {
    "accuracy": ("09_evaluate_variants.py", [], [], 40, False),
    "inference": ("08_measure_inference.py", [], ["accuracy"], 25, True),
    "energy": ("10_measure_variants.py", [], ["accuracy"], 110, True),
    "baseline": ("13_baseline.py", [], [], 20, True),
    "analysis": ("11_analysis.py", [], ["accuracy", "energy"], 55, False),
    "analysis_incl": ("11_analysis.py", ["--parts", "frontier", "--energy-basis", "incl"], ["accuracy", "energy"], 5,
                      False),
    "vizwiz": ("12_vizwiz.py", [], ["accuracy"], 25, False),
}
ANALYSIS_DIR = paths.RESULTS / "analysis" / RUN / STEM


def finished(name: str) -> bool:
    """Steps whose script would redo finished work when started again (the analysis) are skipped here instead."""
    if name == "analysis":
        return all((ANALYSIS_DIR / f).exists() for f in ("frontiers_m4pro.md", "rq2.md", "rq3.md", "attribution.json",
                                                          "batch_check.md"))
    if name == "analysis_incl":
        return (ANALYSIS_DIR / "frontiers_m4pro_inclidle.md").exists()
    return False


def baseline_current() -> bool:
    """Whether the CNN-LSTM baseline's summary (its cost as a ratio to the FP32 reference measured in the same session)
    was written next to this reference model; 11_analysis.py scales that ratio by this model's step-10 FP32."""
    p = paths.RESULTS / "baseline" / "showtell_resnet50_s0" / "summary.json"
    return p.exists() and json.loads(p.read_text()).get("reference") == [RUN, CHECKPOINT]


def preflight() -> list[str]:
    """Problems that would stop a step; also prints what is already there."""
    problems = []
    run_dir = paths.RESULTS / "runs" / RUN
    if not (run_dir / CHECKPOINT).exists() or not (run_dir / "config.json").exists():
        problems.append(f"model missing: {run_dir / CHECKPOINT}")
        return problems
    encoder = json.loads((run_dir / "config.json").read_text())["encoder"].replace("/", "-")
    for s in ("coco_test", "vizwiz_val"):
        for p in PRECISIONS:
            f = paths.FEATURES / feature_name(encoder, p) / f"{s}.pt"
            if not f.exists():
                print(f"note: {f.relative_to(paths.DATA_ROOT)} missing; its step extracts it (adds ~5-10 min)")
    need = [paths.RESULTS / "inference" / "subset_test_500.json",
            paths.RESULTS / "eval" / "_chair_gt_coco_test.json",
            paths.RESULTS / "baseline" / "showtell_resnet50_s0" / "best.pt",
            paths.RESULTS / "baseline" / "showtell_resnet50_s0" / "test_beam3.json"]
    problems += [f"missing: {f.relative_to(paths.IMPL_ROOT)}" for f in need if not f.exists()]
    free_gb = shutil.disk_usage(paths.RESULTS).free / 2**30
    if free_gb < 10:
        problems.append(f"only {free_gb:.0f} GB free on disk")
    if sys.platform == "darwin":
        batt = subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
        if "AC Power" not in batt:
            problems.append("not on AC power: plug the Mac in (the measurements run on AC power)")
        mode = next((ln.split()[-1] for ln in subprocess.run(["pmset", "-g"], capture_output=True, text=True)
                     .stdout.splitlines() if ln.strip().startswith("powermode")), None)
        if mode != "2":
            print(f"note: energy mode is {mode} (powermode); earlier measurements ran in High Power mode (2)")
    for name in STEPS:
        if finished(name):
            print(f"note: {name} has finished outputs and will be skipped")
    return problems


def run_child(cmd: list) -> int:
    """One step to completion; on Ctrl+C wait for the child to save and exit instead of killing it."""
    child = subprocess.Popen([sys.executable, *map(str, cmd)])
    while True:
        try:
            return child.wait()
        except KeyboardInterrupt:
            continue


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", nargs="+", choices=list(STEPS), default=list(STEPS), help="run only these, in order")
    ap.add_argument("--dry-run", action="store_true", help="checks and the plan; nothing runs")
    args = ap.parse_args()
    steps = [s for s in STEPS if s in args.steps]
    print(f"Reference model: {RUN} / {CHECKPOINT} (greenvl/paths.py)")
    problems = preflight()
    total = sum(STEPS[s][3] for s in steps if not finished(s))
    t = time.time()
    print("\nPlan:")
    for s in steps:
        script, extra, deps, minutes, energy = STEPS[s]
        state = "skip (finished)" if finished(s) else f"~{minutes} min, until ~{datetime.fromtimestamp(t + minutes * 60):%H:%M}"
        if not finished(s):
            t += minutes * 60
        print(f"  {s:<14} {script} {' '.join(extra)}".rstrip() + f"   {state}" + ("   [energy]" if energy else ""))
    print(f"About {total / 60:.1f} h in all.")
    if problems:
        print("\nCannot start:\n  " + "\n  ".join(problems))
        sys.exit(1)
    if args.dry_run:
        print("\ndry run: nothing started")
        return

    OUT.mkdir(parents=True, exist_ok=True)
    RunLock(OUT / ".lock")
    status_path = OUT / f"{RUN}_{STEM}.json"
    status = json.loads(status_path.read_text()) if status_path.exists() else {"run": RUN, "checkpoint": CHECKPOINT,
                                                                                "steps": {}}

    def save():
        status_path.write_text(json.dumps(status, indent=1))

    meter = EnergyMeter("mps")
    if meter.available and not meter.counters_live:
        sys.exit("CPU and DRAM energy counters are not live. Open scripts/downstream.command again and enter the "
                 "password (it runs sudo -v first).")
    if meter.keeper_pid:
        os.environ[KEEPER_ENV] = str(meter.keeper_pid)  # every step reuses it: the password is needed once
    failed = set()
    try:
        for s in steps:
            script, extra, deps, minutes, _ = STEPS[s]
            if finished(s):
                status["steps"][s] = status["steps"].get(s) or {"result": "finished earlier"}
                continue
            blocked = [d for d in deps if d in failed]
            if blocked:
                print(f"\n>>> {s}: skipped, it needs {', '.join(blocked)}", flush=True)
                status["steps"][s] = {"result": "skipped", "needs": blocked}
                failed.add(s)
                save()
                continue
            if s.startswith("analysis") and not baseline_current():
                extra = extra + ["--no-baseline"]  # its cost ratio would be to another FP32 model
                print("note: the CNN-LSTM baseline's cost was not measured next to this reference model, so the "
                      "analysis leaves it out", flush=True)
            start = datetime.now()
            print(f"\n>>> {s}: {script} {' '.join(extra)}  ({start:%d %b %H:%M}, ~{minutes} min)", flush=True)
            rc = run_child([SCRIPTS / script, *extra])
            took = (datetime.now() - start).total_seconds() / 60
            status["steps"][s] = {"result": "done" if rc == 0 else ("paused" if rc in (PAUSED, -2) else "failed"),
                                  "exit": rc, "start": start.isoformat(timespec="seconds"),
                                  "minutes": round(took, 1)}
            save()
            if rc in (PAUSED, -2):
                print(f"\nPaused during {s}: its progress is saved. Open scripts/downstream.command to resume.",
                      flush=True)
                sys.exit(PAUSED)
            if rc != 0:
                failed.add(s)
                print(f"\n!!! {s} failed (exit {rc}) after {took:.0f} min; the steps that need it are skipped, the "
                      "others continue.", flush=True)
    finally:
        meter.close()
    print(f"\n=== downstream steps, {datetime.now():%d %b %H:%M}")
    for s in steps:
        r = status["steps"].get(s, {})
        took = f"{r['minutes']:.0f} min" if r.get("minutes") is not None else ""
        print(f"  {s:<14} {r.get('result', '-'):<16} {took}")
    print(f"status: {os.path.relpath(status_path, paths.IMPL_ROOT)}")
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nPaused. To resume, open scripts/downstream.command.", flush=True)
        sys.exit(PAUSED)
