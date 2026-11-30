You are taking over Group 16's LIGN 167 final project (UCSD) on this PC, which has an NVIDIA GPU. The pipeline was built and tested on Lukas's MacBook. That Mac's GPU was throttled (8 W charger), so all 14 training runs now happen here. Nothing has finished training yet.

Read CLAUDE.md, then PROGRESS.md, then HANDOFF.md. Follow HANDOFF.md steps 2-5, then keep everything running and evaluated until the work is done. Hard deadline: every run, evaluation and result finished by end of day Thursday Dec 3, 2026, Pacific time.

Decisions by Lukas (2026-11-30) that replace parts of CLAUDE.md, which hasn't been updated yet:
- Machine: this PC, not the MacBook. CLAUDE.md sections 3 and 6 describe the Mac (`~/anaconda3`, arm64, MPS, `caffeinate`); on this PC use HANDOFF.md instead. Create a new environment for this project only, named `lign167-babylm` (conda if installed, otherwise a venv), and never modify other environments. Install PyTorch 2.15.0 with CUDA plus `requirements-pc.txt`. On Windows, set PYTHONUTF8=1.
- Git: the repo has a private GitHub remote (origin). Commit and push code, configs, docs and `results/` regularly (at least after every finished run). Never commit `data/`, `runs/` or checkpoints.
- The human you work with is the person who started you on this PC. They coordinate with Lukas. "Stop and ask Lukas" in CLAUDE.md section 9 means stop and ask them.
- CLAUDE.md section 2 invariants are unchanged. All 14 runs use this one machine and one precision setting.

Required order:
1. Setup (HANDOFF step 2-3): environment, `python scripts/download.py`, `python -m src.data`, `python -m src.prepare`. Then `python scripts/verify_data.py` must print "DATA IDENTICAL to reference"; if not, stop and ask. Then `python -m pytest -q tests` (all must pass) and `python scripts/smoke_resume.py`.
2. Feasibility gate (HANDOFF step 4): `python scripts/bench.py`. Choose ONE precision for all runs: the most precise of none > tf32 > bf16 whose total fits the deadline with a 15% buffer and >= 10 h reserved at the end for evaluation and analysis. Lower micro-batches if memory runs out. Write a "PC" section in COMPUTE_PLAN.md (measurements, every run with projected start/end) and log the choice in DECISIONS.md. If even bf16 doesn't fit, stop and ask, with options.
3. `python scripts/make_configs.py 6e-4 3e-4 --amp <choice>` (plus micro-batch flags if needed). Commit and push BEFORE training, so every run records a clean git hash. Then `python scripts/start_all.py`.
4. Monitor with `python scripts/status.py` and the logs. Fix problems yourself and log them in DECISIONS.md. Update PROGRESS.md after every finished run (what finished, what's running, ETA, issues) and push. Sanity checks from CLAUDE.md section 7 apply: loss decreasing, BLiMP clearly above 50%, teachers beating students.
5. When runs finish: `python -m src.analysis` and the notebook, then fill in RESULTS_NOTES.md (terse factual bullets only), METHODS_FACTS.md (replace the TBD and Mac hardware/wall-time entries with this PC's), and tick the self-check list in PROGRESS.md with evidence.

Course rule: you may write code, configs, tables, figures and terse bullet notes, but never paper or slide prose. Log what you do in AI_USE_LOG.md.
