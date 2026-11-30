# Handoff: running the experiments on the NVIDIA PC

Status at handoff (2026-11-30): the pipeline is built, tested and validated on Lukas's Mac. **No training run is finished.** The Mac's GPU was throttled (8 W charger), so all 14 training runs move to this PC. All 14 must run on the **same machine with the same settings** so the cells are comparable.

Deadline: every run, evaluation and result must be done by **Thu Dec 3, 23:59 Pacific**. The full plan needs ~53 h on the Mac's GPU; a recent NVIDIA GPU should be several times faster.

If you use Claude Code on the PC: install Claude Code, clone the repo (step 1), `cd` into it and start Claude with the prepared prompt:
- macOS/Linux/Git Bash: `claude "$(cat HANDOFF_PROMPT.md)"`
- Windows PowerShell: `claude (Get-Content -Raw HANDOFF_PROMPT.md)`
It then does steps 2-7 below and asks you when it needs a decision. Otherwise, follow the steps yourself.

**Decisions by Lukas (2026-11-30) that update CLAUDE.md** (CLAUDE.md itself has not been edited yet):
- Training runs on this PC, not the MacBook: CLAUDE.md section 3's machine description and section 6's Mac/conda paths (`~/anaconda3`, arm64, MPS, `caffeinate`) don't apply here; re-run the feasibility gate with `scripts/bench.py`.
- The repo has a **private GitHub remote**: pushing code and `results/` is allowed (never `data/`, `runs/`, checkpoints), replacing "Git: local only, do not push".
- Section 2 invariants are unchanged. All 14 runs use this one machine and one precision setting.

## 0. What you need
- NVIDIA GPU with >= 8 GB VRAM (12+ GB comfortable), recent driver. Windows 10/11 or Linux.
- ~60 GB free disk (checkpoints ~16 GB + 20 GB safety margin + env/data).
- git, and conda (Miniconda/Anaconda) or plain Python 3.11.
- Keep the PC plugged in and set Windows "Sleep" to Never (the orchestrator also blocks sleep while it runs).

## 1. Get the code
```
git clone https://github.com/ohhh25/lign167-babylm.git
cd lign167-babylm
```

## 2. Environment (all commands from the repo root)
```
conda create -n lign167-babylm python=3.11 -y
conda activate lign167-babylm
# PyTorch 2.15.0 with CUDA: use the command from https://pytorch.org/get-started/locally/
#   (pick your CUDA version), e.g.  python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cuXXX
python -m pip install -r requirements-pc.txt
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
Windows only, recommended once: `setx PYTHONUTF8 1` (then open a new terminal). It makes Python read and write UTF-8 files.

## 3. Data, eval pipeline, checks
```
python scripts/download.py        # corpus + official eval code/data, all pinned
python -m src.data                # documents + 2% validation split
python -m src.prepare             # token caches (uses the committed tokenizers; do NOT retrain them)
python scripts/verify_data.py     # must print: DATA IDENTICAL to reference
python -m pytest -q tests         # all must pass
python scripts/smoke_resume.py    # ~5 min: smoke test, exact-resume test, eval of a checkpoint
```
If `verify_data.py` reports a mismatch, stop: the data on the PC differs from the reference build.

## 4. Feasibility gate on the PC (CLAUDE.md section 3)
```
python scripts/bench.py           # ~10 min; writes results/bench_cuda.json
```
It measures hard student, teacher and distilled student, for both tokenizers, at `amp` = none (fp32), tf32 and bf16.
- Choose **one** precision for **all** runs: the most precise one whose total fits the schedule. Order of preference: `none` > `tf32` > `bf16`. Hours per run are printed; total = 3 x (hard BPE + hard Unigram + distill BPE + distill Unigram) + teacher BPE + teacher Unigram. Keep a 15% buffer and >= 10 h before the deadline for evaluation and analysis.
- If a run is out of memory, lower micro-batches (tokens per optimizer step stay 8,192): e.g. `--teacher_mb 4 --distill_mb 4`.
- Write the numbers and the choice into `COMPUTE_PLAN.md` (new "PC" section) and `DECISIONS.md`.

Then regenerate configs with that choice (the LRs stay: 6e-4 students from the shared LR check, 3e-4 teachers):
```
python scripts/make_configs.py 6e-4 3e-4 --amp tf32          # example; add --teacher_mb/--distill_mb if needed
git commit -am "Configs for PC: amp=..., micro-batches=..."   # commit BEFORE training, so runs record a clean hash
```

## 5. Run everything
```
python scripts/start_all.py       # starts orchestrator (training + GPU evals) and AoA worker, detached
python scripts/status.py          # one-screen status, any time
python scripts/stop_all.py        # pause; start_all.py resumes exactly where it stopped
```
- Order: hard students seed 0 (a, b) -> teachers -> distilled seed 0 (c, d) -> all cells seed 1 -> seed 2 -> backfill evals.
- Logs: `runs/orchestrator.log`, `runs/aoa_worker.log`, `runs/<run>/train.log`, `runs/<run>/metrics.csv`.
- Everything resumes after a crash or reboot: just run `start_all.py` again.

## 6. Sharing results back
- `results/` (all metrics JSON/CSV) is in git: commit and push it regularly, e.g. after each finished run:
  `git add results && git commit -m "results: <run>" && git push`.
- `runs/` (checkpoints, ~16 GB) and `data/` are NOT in git. Keep them on the PC until the paper is done.
- Update `PROGRESS.md` (what finished, what's running, ETA, issues) when you push.

## 7. Analysis (once runs finish; works on partial results too)
```
python -m src.analysis           # all tables (results/*.csv|md) + figures (results/figures)
jupyter nbconvert --execute --to notebook --inplace notebooks/analysis.ipynb
```

## What carries over from the Mac (valid, do not redo)
- Data split, tokenizers (committed), token caches (verified by checksum).
- Student LR 6e-4 from the shared LR check (`results/lr_check/`, DECISIONS.md).
- Validation of the official eval pipeline on the official baseline (BLiMP 65.23 / supplement 57.25; `results/official/_baseline/`).
- The Mac's partial run `a_bpe_hard_s0` is discarded (runs/ is not in git).
