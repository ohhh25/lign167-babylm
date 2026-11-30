"""Start (or resume) everything detached, on any OS:  python scripts/start_all.py

Launches scripts/orchestrate.py (training + GPU evals, keeps the machine awake) and
scripts/aoa_worker.py unless they are already running. Logs: runs/orchestrator.log, runs/aoa_worker.log.
"""
import os
import subprocess
import sys
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "runs").mkdir(exist_ok=True)


def running(script: str) -> bool:
    for p in psutil.process_iter(["cmdline"]):
        try:
            if any(script in str(c) for c in (p.info["cmdline"] or [])) and p.pid != os.getpid():
                return True
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass
    return False


def launch(script: str, log: str) -> None:
    if running(script):
        print(f"{script}: already running")
        return
    f = open(ROOT / "runs" / log, "a")
    kw = dict(cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
              env={**os.environ, "PYTHONUTF8": "1", "PYTHONUNBUFFERED": "1"})
    if sys.platform == "win32":
        kw["creationflags"] = subprocess.DETACHED_PROCESS | subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        kw["start_new_session"] = True
    p = subprocess.Popen([sys.executable, f"scripts/{script}"], **kw)
    print(f"{script}: started pid {p.pid}, log runs/{log}")


if __name__ == "__main__":
    if sys.platform == "darwin":
        w = subprocess.run(["system_profiler", "SPPowerDataType"], capture_output=True, text=True).stdout
        watt = [l.split(":")[1].strip() for l in w.splitlines() if "Wattage" in l]
        print("AC charger wattage:", watt[0] if watt else "none (on battery!)")
        if not watt or int(watt[0]) < 60:
            print("WARNING: < 60 W: the GPU will throttle. Use the MacBook's own charger.")
    launch("orchestrate.py", "orchestrator.log")
    launch("aoa_worker.py", "aoa_worker.log")
