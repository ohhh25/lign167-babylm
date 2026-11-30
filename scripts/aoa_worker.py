"""CPU worker for the official AoA evaluation, running alongside GPU training.

    nohup ~/anaconda3/envs/lign167-babylm/bin/python scripts/aoa_worker.py > runs/aoa_worker.log 2>&1 &

Polls for finished runs (runs/<run>/DONE) in plan order and runs src.eval_official aoa on the CPU
with 4 threads (measured: ~5% training slowdown, ~150 s per student checkpoint). Resumable: the
official extractor writes a per-checkpoint resume file, and finished runs (aoa_score.json) are
skipped. Exits when all planned runs have an AoA score.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from orchestrate import PLAN, ROOT, RES, RUNS, log  # noqa: E402

ENV = {**os.environ, "EVAL_DEVICE": "cpu", "OMP_NUM_THREADS": "4", "PYTORCH_ENABLE_MPS_FALLBACK": "1"}


def aoa_done(run: str) -> bool:
    return (RES / "official" / run / "main/zero_shot/causal/AoA_word/aoa_score.json").exists()


def main() -> None:
    log(f"aoa worker start pid={os.getpid()}")
    fails: dict[str, int] = {}
    while True:
        todo = [r for r in PLAN if not aoa_done(r)]
        if not todo:
            log("AOA ALL DONE")
            return
        ready = [r for r in todo if (RUNS / r / "DONE").exists() and fails.get(r, 0) < 3]
        if not ready:
            time.sleep(300)
            continue
        run = ready[0]
        log(f"AOA {run}")
        with open(RUNS / run / "aoa.log", "a") as f:
            rc = subprocess.call([sys.executable, "-c",
                                  "import torch; torch.set_num_threads(4); import sys; "
                                  "sys.argv=['x','aoa','--run','runs/" + run + "']; "
                                  "from src.eval_official import main; main()"],
                                 cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=ENV)
        if rc != 0:
            fails[run] = fails.get(run, 0) + 1
            log(f"AOA {run} failed rc={rc} (attempt {fails[run]})")
        else:
            log(f"AOA DONE {run}")
            if run.startswith("teacher"):
                prune_teacher(run)


def prune_teacher(run: str) -> None:
    """Delete a teacher's fp16 intermediate checkpoints once AoA, fast BLiMP and surprisal exist for
    all of them (disk margin; DECISIONS.md). The fp32 final checkpoint is kept."""
    from orchestrate import CKPTS, fast_done, surprisal_done
    inter = [c for c in CKPTS[:-1] if (RUNS / run / c).is_dir() and not (RUNS / run / c).is_symlink()]
    for _ in range(72):  # wait up to 6 h for the GPU evals of this teacher
        if all(fast_done(run, c) and surprisal_done(run, c) for c in inter):
            break
        time.sleep(300)
    else:
        log(f"PRUNE {run}: GPU evals not finished, keeping checkpoints")
        return
    import shutil
    for c in inter:
        shutil.rmtree(RUNS / run / c)
    log(f"PRUNED {run}: deleted {len(inter)} intermediate checkpoints (evaluated)")


if __name__ == "__main__":
    main()
