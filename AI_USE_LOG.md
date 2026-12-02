# AI use log

Tool: Claude Code (model: Claude Opus 5.5), run as an autonomous agent per CLAUDE.md.

| Date | What the AI did / decided |
|---|---|
| 2026-11-30 | Read CLAUDE.md and the proposal. Checked hardware, conda (arm64, OK) and disk. Found 13.8 GB free, below the §9 disk margin. Wrote the BLOCKED entry in PROGRESS.md with measured cache sizes and options. No code written yet. |
| 2026-11-30 | Wrote all code in `src/`, `scripts/`, `tests/` (data split, tokenizers, GPT-2 model, distillation loss, resumable trainer, official-eval wrapper, bits-per-word / frequency analysis, bootstrap analysis, figures, notebook). Chose: document definition, 2% split, data order, AdamW settings, warmup/cosine schedule in words, 1M-word warmup, teacher LR 3e-4. Ran benchmark, smoke/resume test, baseline eval check, shared student LR check (picked 6e-4). Wrote COMPUTE_PLAN, DECISIONS, METHODS_FACTS (bullet facts), REVIEW_GUIDE, README_SETUP. Started the 14-run orchestrator. |
| 2026-11-30 | Diagnosed GPU throttling (8 W charger); paused runs. Prepared handoff to an NVIDIA PC: made code CUDA/Windows-compatible, added cross-platform launch/bench/verify scripts, data checksums, HANDOFF.md, private GitHub repo (Lukas's decision). |
| 2026-11-30 | On the groupmate's NVIDIA PC: created the venv (uv, Python 3.11, torch 2.15.0+cu132), put repo/caches on D:, rebuilt data (checksum identical), ran tests, smoke/resume test and `bench.py`. Chose fp32 for all runs (feasibility gate passes). Wrote the PC section of COMPUTE_PLAN and the DECISIONS entry; regenerated configs; started the orchestrator. |
| 2026-12-01 | Monitored all 14 runs; logged results per run. Fixed two backfill eval bugs in `src/eval_official.py` (official reading/run.py has no main(): run via runpy; entity tracking batch 64 overflowed VRAM: batch 8, score verified identical). Ran `src.analysis` + notebook; computed frequency-bin and per-word AoA contrasts; wrote RESULTS_NOTES.md (bullets/tables only), filled METHODS_FACTS hardware/wall time, ticked PROGRESS self-checks. No paper/slide prose. |
| 2026-12-01 | Added the 4th seed (s3) to the orchestrator plan at the user's request; ran it, re-ran analysis/notebook with 4 seeds, updated RESULTS_NOTES (bullets/tables), METHODS_FACTS, PROGRESS. No paper/slide prose. |
