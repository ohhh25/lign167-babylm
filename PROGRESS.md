# PROGRESS

## PAUSED: waiting for a proper charger (2026-11-30 14:15 PST, Lukas's request)
- Cause: AC charger supplies **8 W**, battery 8% (condition "Service Recommended"); GPU throttled to ~1.5k tok/s vs 11.2k measured.
- All processes stopped (orchestrator, training, AoA worker). Nothing running.
- Resume point: `a_bpe_hard_s0` at step 184 / 1,004,056 words (state saved with `chck_1M`). Steps 184-280 trained while throttled are discarded and will be redone (their rows remain in `metrics.csv`; analysis keeps the last row per step).
- **To resume** (with the MacBook's own >= 67 W charger connected directly): `bash scripts/resume.sh` (prints the charger wattage and warns if < 60 W), or ask Claude to resume.
- Schedule: full plan needs ~53 h at full speed + 15% buffer = ~61 h; deadline minus 10 h reserve = Thu 13:59. Latest start that keeps the full plan: ~**Tue Dec 1, 01:00**. Later than that, the backfill evals get cut first, then a seed-2 decision is needed.

## Current status (2026-11-30 14:10 PST)
- **Running** (detached, resumable):
  - Orchestrator: PID see `runs/orchestrator_status.json`; log `runs/orchestrator.log`; currently training `a_bpe_hard_s0` (log `runs/a_bpe_hard_s0/train.log`, ETA ~15:55).
  - AoA worker (CPU): log `runs/aoa_worker.log`; waits for finished runs.
- Plan + ETAs: `COMPUTE_PLAN.md` (all 14 runs + critical evals projected to end Thu Dec 3 ~01:40; backfill ~11:20).
- To resume after a crash/reboot: `cd project && nohup caffeinate -dimsu ~/anaconda3/envs/lign167-babylm/bin/python scripts/orchestrate.py >> runs/orchestrator.log 2>&1 &` and `nohup ~/anaconda3/envs/lign167-babylm/bin/python scripts/aoa_worker.py >> runs/aoa_worker.log 2>&1 &`.

## Status log

### 2026-11-30 14:10 PST: feasibility gate passed, training started
- Done: env `lign167-babylm` (arm64, MPS OK); git repo; data split (`data/processed/split_stats.json`); BPE + Unigram tokenizers (16,384 each, identical components; `results/tokenizer_stats.md`); model/loss/trainer/eval code; 27 pytest tests pass; throughput benchmark; smoke + exact-resume test; official pipeline reproduces baseline (BLiMP 65.23 / supplement 57.25); shared LR check -> student LR 6e-4 (`DECISIONS.md`); `COMPUTE_PLAN.md`.
- Disk: 33.4 GB free; teacher intermediates pruned after evaluation (see DECISIONS); guard in orchestrator.
- Next: orchestrator runs everything in order; I check in, evaluate, and fill results/RESULTS_NOTES.md as runs finish.
- Issues: none blocking. EWoK skipped (gated; needs an HF token if wanted).


### 2026-11-30 12:15 PST
- Done: read CLAUDE.md and the proposal; checked the machine: M1 Pro, 16 GB RAM, arm64; conda 25.1.1 at `~/anaconda3` (osx-arm64, native). Existing envs: base, fun, kaggle, ranalab, rl, xyz (untouched).
- Running: nothing.
- Next (once disk is resolved): create env `lign167-babylm`, git init, data/tokenizers/model/train/distill/eval code + pytest, smoke test, throughput measurement, `COMPUTE_PLAN.md`.
- Issues: disk (above).

## Self-check list (§7)
- [ ] Same corpus revision and split for every run; tokenizers trained on the training split only
- [ ] Both tokenizers have 16,384 vocab and identical normalizer, pre-tokenizer and special tokens
- [ ] Student architecture and parameter count identical across all four cells
- [ ] Words seen per run = plan (5 epochs); teacher + student ≤ 100M
- [ ] Same data order, seeds and hyperparameters across cells; only tokenizer and condition differ
- [ ] Distillation uses α=0.5, T=2, a frozen teacher and a matching tokenizer
- [ ] Checkpoint schedule followed
- [ ] All metrics from the official pipeline, plus bits per word and the frequency analysis
- [ ] Every reported number traces to a file in `results/`

## History
### RESOLVED 2026-11-30 13:58: former BLOCKED entry (disk)

**Problem.** CLAUDE.md §9 says to stop if projected disk use exceeds free space minus 20 GB.
- Free space on the system disk: **13.8 GB** (`diskutil info /`: Container Free Space 13.8 GB; APFS container 97.2% used; nothing purgeable reported).
- Free space minus 20 GB = **−6.2 GB**, so any project disk use breaks the rule. The machine is already below the safety margin.

**Projected project disk use** (estimate; to be replaced by measured sizes):

| Item | fp32 everywhere | fp16 intermediate + fp32 final |
|---|---|---|
| Student ckpts (12 runs × 14 ckpts, 27M params ≈ 108 MB fp32) | 18 GB | 9.7 GB |
| Teacher ckpts (2 runs × 14 ckpts, 98M params ≈ 392 MB fp32) | 11 GB | 5.9 GB |
| Latest resume state (optimizer etc., one per active run) | ~1.5 GB | ~1.5 GB |
| Conda env (torch, transformers, datasets, eval pipeline deps) | ~3 GB | ~3 GB |
| Corpus + tokenized caches + eval data | ~1.5 GB | ~1.5 GB |
| **Total** | **~35 GB** | **~22 GB** |

Required free space = projected + 20 GB margin: **~42 GB** (fp16 plan), so **~28 GB more** must be freed.

**Options**
1. **Free ≥ 30 GB on the internal disk (recommended).** Measured candidates (Lukas decides; nothing deleted):
   - `~/anaconda3/pkgs` package cache: 9.3 GB. `conda clean --all` drops cached tarballs and unused packages; existing envs keep working. I can run this with your OK.
   - `~/Library/Caches`: 11 GB (app caches; mostly regenerable).
   - iOS 18.0 Simulator runtime: ~8.6 GB (`xcrun simctl runtime list` / delete, if not needed).
   - `~/Downloads`: 4.0 GB.
2. **External SSD.** Put `runs/`, `data/` and `HF_HOME` on it (symlinks from the repo). Needs ≥ 40 GB free on the drive, and it must stay plugged in for ~3.5 days.
3. **Thin the checkpoints** (changes the §2 checkpoint invariant, so needs approval): keep the full 1M…50M schedule only for seed 0 (the only seed with intermediate evals), and keep only final fp32 checkpoints for seeds 1–2 and the teachers. That makes checkpoints ~4–5 GB and the total ~10 GB. It still needs ~16 GB more freed to respect the 20 GB margin.
4. **Offload runs to Colab or DSMLP** (needs accounts). This also addresses the compute risk below.

**Recommendation:** Option 1 (run `conda clean --all`, plus clear caches/simulator) to reach ≥ 42 GB free, with fp16 intermediate checkpoints. If you also approve installing the conda env now (~3 GB, leaving ~10 GB free), I can build and test the pipeline and measure throughput while you clear space, so no time is lost.

**Compute (not yet measured):** the deadline is Thu Dec 3, 23:59 PST, ~84 h from now. The CLAUDE.md prior of 35–65 h of training, plus ≥ 10 h reserved for eval/analysis, a 15% buffer and ~6 h of setup, may not fit. The feasibility gate (§3) still has to be run once the env exists; it may also come back BLOCKED.

---

### Update 2026-11-30 12:35 PST
- With Lukas's approval: cleared `~/Library/Caches` (~10 GB freed). `conda clean --all` freed 0 B because the 9.3 GB in `pkgs` is hard-linked into existing envs, so it was never spare space (my earlier estimate was wrong). `~/Downloads` untouched per Lukas.
- **Free now: 25.2 GB.** Full fp16 plan needs ~42 GB free (short ~17 GB). The thinned-checkpoint plan (option 3) needs ~31 GB free (short ~6 GB).
- Remaining large candidates (Lukas decides): `~/Desktop` 83 GB, `~/Documents` 21 GB, `~/epi2melabs` 7.2 GB, `~/Music` 5.8 GB, `~/.android` 2.2 GB + `~/.gradle` 2.0 GB (Android build caches), iOS 18 simulator runtime ~8.6 GB. Unused conda envs: xyz 3.1 GB, ranalab 2.6 GB, kaggle 1.2 GB, rl 0.8 GB, fun 0.3 GB.

