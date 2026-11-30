"""Stop the orchestrator, AoA worker and any training/eval subprocess:  python scripts/stop_all.py
Training resumes from the last saved state (written every 20 min and at every checkpoint)."""
import psutil

KEYS = ["scripts/orchestrate.py", "scripts/aoa_worker.py", "src.train", "src.eval_official", "src.eval_surprisal",
        "scripts\\orchestrate.py", "scripts\\aoa_worker.py"]
procs = []
for p in psutil.process_iter(["cmdline"]):
    try:
        cmd = " ".join(p.info["cmdline"] or [])
        if any(k in cmd for k in KEYS) and "stop_all" not in cmd:
            procs.append(p)
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        pass
# parents first, so the orchestrator does not restart a killed training job
procs.sort(key=lambda p: 0 if "orchestrate" in " ".join(p.cmdline()) or "aoa_worker" in " ".join(p.cmdline()) else 1)
for p in procs:
    print("stopping", p.pid, " ".join(p.cmdline())[:100])
    p.terminate()
psutil.wait_procs(procs, timeout=20)
print("done")
