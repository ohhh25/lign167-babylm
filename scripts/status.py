"""Print a one-screen status of all runs:  python scripts/status.py"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchestrate import PLAN, RES, RUNS  # noqa: E402

procs = subprocess.run(["pgrep", "-fl", "orchestrate|aoa_worker|src.train|src.eval"], capture_output=True, text=True).stdout
print("processes:\n  " + "\n  ".join(l[:110] for l in procs.strip().splitlines()) if procs.strip() else "processes: NONE RUNNING")
st = RUNS / "orchestrator_status.json"
if st.exists():
    print("orchestrator:", st.read_text().replace("\n", " "))
print(f"free disk: {shutil.disk_usage(RUNS).free / 1e9:.1f} GB")
print(f"{'run':24} {'train':>12} {'blimp':>7} {'bpw':>7} {'aoa':>8}")
for r in PLAN:
    rd = RUNS / r
    if (rd / "DONE").exists():
        tr = "done"
    elif (rd / "train.log").exists():
        last = [l for l in (rd / "train.log").read_text().splitlines() if " step " in l]
        tr = last[-1].split()[3] if last else "started"
    else:
        tr = "-"
    rep = RES / "official" / r / "chck_50M/zero_shot/causal/blimp/blimp_filtered/best_temperature_report.txt"
    bl = rep.read_text().split("### AVERAGE ACCURACY")[1].split()[0] if rep.exists() else "-"
    sp = RES / "surprisal" / r / "chck_50M.json"
    bpw = f"{json.loads(sp.read_text())['bits_per_word']:.3f}" if sp.exists() else "-"
    ao = RES / "official" / r / "main/zero_shot/causal/AoA_word/aoa_score.json"
    aoa = f"{json.loads(ao.read_text())['aoa']:.3f}" if ao.exists() else "-"
    print(f"{r:24} {tr:>12} {bl:>7} {bpw:>7} {aoa:>8}")
