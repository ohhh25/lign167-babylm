"""Print a one-screen status of all runs:  python scripts/status.py"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchestrate import PLAN, RES, RUNS  # noqa: E402

import psutil  # noqa: E402
procs = []
for p in psutil.process_iter(["pid", "cmdline"]):
    try:
        cmd = " ".join(p.info["cmdline"] or [])
        if any(k in cmd for k in ["orchestrate", "aoa_worker", "src.train", "src.eval"]) and "status.py" not in cmd:
            procs.append(f"{p.info['pid']} {cmd[:110]}")
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
print("processes:\n  " + "\n  ".join(procs) if procs else "processes: NONE RUNNING")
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
