"""Resumable orchestrator: trains all runs in the CLAUDE.md run order, one at a time on the GPU,
and runs the GPU evaluations for each run as soon as it finishes.

    python scripts/start_all.py        # starts this + the AoA worker detached (any OS)
    python scripts/orchestrate.py      # or run it in the foreground

Safe to kill and restart at any time: training resumes from runs/<run>/state/latest.pt and every
evaluation step is skipped if its output already exists. AoA runs separately on the CPU
(scripts/aoa_worker.py).

Evaluations per finished run (GPU):
  - official full zero-shot suite on the final model (chck_50M -> final)
  - official fast BLiMP + supplement on every checkpoint      [seed 0 students; others in backfill]
  - held-out bits/word + frequency-bin surprisal on every checkpoint [seed 0 students; others: final, then backfill]
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable
RUNS = ROOT / "runs"
RES = ROOT / "results"
STATUS = RUNS / "orchestrator_status.json"
ENV = {**os.environ, "PYTORCH_ENABLE_MPS_FALLBACK": "1", "PYTHONUTF8": "1"}
sys.path.insert(0, str(ROOT))
from src.common import resolve_ckpt  # noqa: E402

PLAN = [
    "a_bpe_hard_s0", "b_unigram_hard_s0",
    "teacher_bpe", "teacher_unigram",
    "c_bpe_distill_s0", "d_unigram_distill_s0",
    "a_bpe_hard_s1", "b_unigram_hard_s1", "c_bpe_distill_s1", "d_unigram_distill_s1",
    "a_bpe_hard_s2", "b_unigram_hard_s2", "c_bpe_distill_s2", "d_unigram_distill_s2",
    # 4th seed, added 2026-12-01 after the 14 runs finished (approved; see DECISIONS.md)
    "a_bpe_hard_s3", "b_unigram_hard_s3", "c_bpe_distill_s3", "d_unigram_distill_s3",
]
CKPTS = [f"chck_{i}M" for i in range(1, 11)] + [f"chck_{i}M" for i in (20, 30, 40, 50)]


def log(msg: str) -> None:
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def status(**kw) -> None:
    cur = json.loads(STATUS.read_text()) if STATUS.exists() else {}
    cur.update(kw, updated=time.strftime("%Y-%m-%d %H:%M:%S"), pid=os.getpid())
    STATUS.write_text(json.dumps(cur, indent=2))


def sh(args: list[str], logfile: Path) -> int:
    with open(logfile, "a") as f:
        f.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} {' '.join(args)}\n")
        f.flush()
        return subprocess.call(args, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT, env=ENV)


def is_seed0_student(run: str) -> bool:
    return run.endswith("_s0") and not run.startswith("teacher")


# measured checkpoint sizes (bytes): fp16 intermediate / fp32 final / optimizer state
SIZE = {"student": (55e6, 110e6, 0.35e9), "teacher": (196e6, 392e6, 1.2e9)}
MARGIN = 20e9


def disk_ok() -> tuple[bool, float, float]:
    """CLAUDE.md section 9: stop if projected disk use exceeds free space minus 20 GB.

    Projection = remaining checkpoints of every unfinished run (teacher intermediates count once,
    since they are deleted after evaluation) + one optimizer state.
    """
    free = shutil.disk_usage(ROOT).free
    # simulate future disk use in PLAN order and take the peak increment over today's usage:
    # a run adds its checkpoints + an optimizer state while training; the state is deleted at the
    # end; a teacher's intermediates are deleted by the AoA worker during the *next* run.
    used, peak, pending_teacher = 0.0, 0.0, 0.0
    for r in PLAN:
        if (RUNS / r / "DONE").exists():
            continue
        kind = "teacher" if r.startswith("teacher") else "student"
        inter, final, state = SIZE[kind]
        have = sum(1 for p in (RUNS / r).glob("chck_*M") if p.is_dir() and not p.is_symlink())
        add = max(0, 13 - have) * inter + final
        peak = max(peak, used + add + state)
        used += add
        used -= pending_teacher           # previous teacher pruned during this run
        pending_teacher = 13 * inter if kind == "teacher" else 0.0
    need = peak
    return need <= free - MARGIN, need, free


def fast_done(run: str, rev: str) -> bool:
    return (RES / "official" / run / rev / "zero_shot/causal/blimp/supplement_fast/best_temperature_report.txt").exists()


def surprisal_done(run: str, rev: str) -> bool:
    return (RES / "surprisal" / run / f"{rev}.json").exists()


def train(run: str) -> bool:
    rd = RUNS / run
    if (rd / "DONE").exists():
        return True
    rd.mkdir(parents=True, exist_ok=True)
    for attempt in range(3):
        status(current=run, phase="train", attempt=attempt)
        log(f"TRAIN {run} attempt {attempt}")
        rc = sh([PY, "-m", "src.train", "--config", f"configs/{run}.yaml"], rd / "stdout.log")
        if (rd / "DONE").exists():
            log(f"TRAIN DONE {run}")
            return True
        log(f"TRAIN {run} exited rc={rc} without DONE; retrying (resume)")
        time.sleep(30)
    return False


def evals(run: str, all_ckpts: bool) -> None:
    rd = RUNS / run
    elog = rd / "eval.log"
    status(current=run, phase="eval")
    marker = RES / "official" / run / "FULL_BLIMP_DONE"
    if not marker.exists():
        log(f"EVAL full_blimp {run}")
        if sh([PY, "-m", "src.eval_official", "full_blimp", "--run", f"runs/{run}"], elog) == 0:
            marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    revs = [r for r in CKPTS if resolve_ckpt(rd, r) is not None] if all_ckpts else ["chck_50M"]
    for rev in revs:
        if not surprisal_done(run, rev):
            sh([PY, "-m", "src.eval_surprisal", "--run", f"runs/{run}", "--revision", rev], elog)
        if all_ckpts and not fast_done(run, rev):
            sh([PY, "-m", "src.eval_official", "fast", "--run", f"runs/{run}", "--revision", rev], elog)
    log(f"EVAL DONE {run} (all_ckpts={all_ckpts})")


def keep_awake() -> None:
    """Stop the OS from sleeping while this process lives (macOS: caffeinate; Windows: API call)."""
    if sys.platform == "darwin":
        subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())])
    elif sys.platform == "win32":
        import ctypes
        ES_CONTINUOUS, ES_SYSTEM_REQUIRED = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED)


def main() -> None:
    log(f"orchestrator start pid={os.getpid()} platform={sys.platform}")
    keep_awake()
    for run in PLAN:
        if not (ROOT / "configs" / f"{run}.yaml").exists():
            log(f"missing config for {run}; stopping")
            status(current=run, phase="BLOCKED_missing_config")
            return
        ok, need, free = disk_ok()
        if not (RUNS / run / "DONE").exists() and not ok:
            log(f"BLOCKED disk: projected {need/1e9:.1f} GB > free {free/1e9:.1f} GB - 20 GB; stopping")
            status(current=run, phase="BLOCKED_disk", projected_gb=need / 1e9, free_gb=free / 1e9)
            return
        if not train(run):
            log(f"FAILED {run} after 3 attempts; stopping orchestrator")
            status(current=run, phase="FAILED")
            return
        # free disk: optimizer state is only needed to resume an unfinished run
        st = RUNS / run / "state" / "latest.pt"
        if st.exists():
            st.unlink()
        # seed-0 students and teachers: every checkpoint now (teacher intermediates get deleted
        # by the AoA worker once evaluated, to stay inside the disk margin)
        evals(run, all_ckpts=is_seed0_student(run) or run.startswith("teacher"))
    # backfill 1: rest of the final-model zero-shot suite (entity tracking, COMPS, reading)
    for run in PLAN:
        marker = RES / "official" / run / "FULL_EXTRA_DONE"
        if not marker.exists():
            status(current=run, phase="eval_extra")
            log(f"EVAL full_extra {run}")
            if sh([PY, "-m", "src.eval_official", "full_extra", "--run", f"runs/{run}"], RUNS / run / "eval.log") == 0:
                marker.write_text(time.strftime("%Y-%m-%d %H:%M:%S"))
    # backfill 2: intermediate evals for seeds 1-2 (if time allows)
    for run in PLAN:
        if not is_seed0_student(run):
            evals(run, all_ckpts=True)
    status(current=None, phase="ALL_DONE")
    log("ALL DONE")


if __name__ == "__main__":
    main()
