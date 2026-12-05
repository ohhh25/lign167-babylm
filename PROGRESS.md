# PROGRESS

## 2026-11-30 17:30 PST: running on the NVIDIA PC
- Done: venv `D:\envs\lign167-babylm` (Python 3.11.14, torch 2.15.0+cu132, RTX 5060 Ti 16 GB); repo at `D:\lign167-babylm`; download + data + token caches (`verify_data.py`: DATA IDENTICAL); 29/29 tests; `smoke_resume.py` SMOKE OK; `bench.py` -> fp32 for all runs (`COMPUTE_PLAN.md` PC section, `DECISIONS.md`). Commit 17aa6fd pushed before training.
- Running: orchestrator (`runs/orchestrator.log`, status `runs/orchestrator_status.json`) training `a_bpe_hard_s0` at ~39.6k tok/s (loss 6.46 -> 5.69 by step 100); AoA worker (`runs/aoa_worker.log`).
- ETA: all 14 runs + critical evals Tue 01 ~13:10 PST; backfill by ~Tue 01 23:00.
- Resume after crash/reboot: `cd D:\lign167-babylm; D:\envs\lign167-babylm\Scripts\python.exe scripts/start_all.py`. Status: `... scripts/status.py`.
- Issues: none.
- 18:05 a_bpe_hard_s0 DONE (train 31 min, evals 11 min): BLiMP filtered 64.60, supplement 58.24, bpw 7.342. b_unigram_hard_s0 training. AoA for a running on the worker.
- 18:57 b_unigram_hard_s0 DONE (train 42 min, evals 11 min): BLiMP filtered 66.07, supplement 59.07, bpw 7.372. AoA a done; AoA b running. teacher_bpe training (ETA ~20:45).
- 20:53 teacher_bpe DONE (train 1.66 h, evals 16 min): BLiMP filtered 66.37, supplement 60.88, bpw 7.140; beats BPE student (64.60 / 58.24 / 7.342). teacher_unigram training (ETA ~23:10). Projected all 14 runs + critical evals ~Tue 01 10:30-11:00.
- 23:14 teacher_unigram DONE (train 2.0 h, evals 18 min): BLiMP filtered 67.31, supplement 58.16, bpw 7.122. Beats Unigram student on BLiMP (66.07) and bpw (7.372); slightly below it on supplement (59.07), flagged in DECISIONS. c_bpe_distill_s0 training (CE + KL decreasing, ~14.8k tok/s while AoA shares the GPU).
- 00:38 c_bpe_distill_s0 DONE (train 1.22 h, evals 11 min): BLiMP filtered 65.20, supplement 59.93, bpw 7.249 (vs hard a_s0: 64.60 / 58.24 / 7.342). d_unigram_distill_s0 training (ETA ~02:20).
- 02:16 d_unigram_distill_s0 DONE (train 1.43 h, evals 12 min): BLiMP filtered 66.38, supplement 56.83, bpw 7.265 (vs hard b_s0: 66.07 / 59.07 / 7.372). Seed 0 complete for all cells + teachers. Seeds 1-2 next; a_bpe_hard_s1 training.
- 02:52 a_bpe_hard_s1 DONE: BLiMP filtered 64.30, supplement 58.48, bpw 7.348. Seed 0 was 64.60 / 58.24 / 7.342. b_unigram_hard_s1 training.
- 03:35 b_unigram_hard_s1 DONE: BLiMP filtered 66.20, supplement 58.11, bpw 7.353. Seed 0 was 66.07 / 59.07 / 7.372. c_bpe_distill_s1 training.
- 04:50 c_bpe_distill_s1 DONE: BLiMP filtered 65.60, supplement 60.56, bpw 7.248. Seed 0 was 65.20 / 59.93 / 7.249. d_unigram_distill_s1 training.
- 06:21 d_unigram_distill_s1 DONE: BLiMP filtered 67.01, supplement 57.60, bpw 7.272. Seed 0 was 66.38 / 56.83 / 7.265. Seed 1 complete. a_bpe_hard_s2 training.
- 06:58 a_bpe_hard_s2 DONE: BLiMP filtered 65.18, supplement 58.93, bpw 7.35. Seeds 0/1: 64.60/64.30 BLiMP. b_unigram_hard_s2 training.
- 07:42 b_unigram_hard_s2 DONE: BLiMP filtered 65.44, supplement 59.95, bpw 7.342. Seeds 0/1: 66.07/66.20 BLiMP. c_bpe_distill_s2 training.
- 08:58 c_bpe_distill_s2 DONE: BLiMP filtered 65.71, supplement 60.77, bpw 7.236. Seeds 0/1: 65.20/65.60 BLiMP. d_unigram_distill_s2 (last run) training.
- 10:29 d_unigram_distill_s2 DONE: BLiMP filtered 66.59, supplement 59.22, bpw 7.265. ALL 14 RUNS TRAINED (17.1 h after start). Backfill (entity tracking / COMPS / reading, then seed 1-2 intermediate evals) running; AoA d_s2 running.
- 2026-12-01 13:53 backfill DONE: entity tracking / COMPS / reading for all 14 final models, intermediate evals for seeds 1-2 (fixes in `DECISIONS.md`). ~14:10 `python -m src.analysis` + notebook re-run (exit 0); `RESULTS_NOTES.md` written; self-check list ticked; tests 29/29. Headline: interaction (d-b)-(c-a) = -0.06 BLiMP [-0.32, 0.19]; RQ1 b-a +1.22; distill gain +0.81 BPE / +0.75 Unigram.
- 2026-12-01 20:39 seed 3 DONE (4 runs trained 15:46–19:49, all evals by 20:39; user-approved, `DECISIONS.md`). Analysis + notebook re-run with 4 seeds; `RESULTS_NOTES.md`, `METHODS_FACTS.md` updated. Headline (4 seeds): interaction +0.06 BLiMP [-0.16, 0.29]; RQ1 b-a +1.24; distill gain +0.84 BPE / +0.90 Unigram.
- 2026-12-05 14:50 reproducibility check on Lukas's Mac (fresh clone of cd90c1e): `src.analysis` regenerated all 16 tables byte-identical (incl. bootstrap CIs) and all 8 figure PNGs byte-identical; the 8 PDFs differ only in their embedded CreationDate. No files changed.

## HANDOFF to the NVIDIA PC (2026-11-30, Lukas's decision)
- Mac stays paused (8 W charger throttled the GPU ~6x). All 14 runs will run on a groupmate's NVIDIA PC instead: **follow `HANDOFF.md`**.
- Repo: https://github.com/ohhh25/lign167-babylm (private); groupmate has write access (pushes as `pluchus`).
- Code made cross-platform: CUDA > MPS > CPU everywhere; Windows-safe final checkpoint (`chck_50M` resolved to `final/` without symlinks); Python launchers `scripts/start_all.py`, `stop_all.py`, `status.py`, `bench.py`, `smoke_resume.py`, `download.py`, `verify_data.py` (data checksums in `data_checksums.json`); precision `amp` option adds `tf32`. 29 tests pass on the Mac.
- Mac partial run `a_bpe_hard_s0` (184 steps) is discarded; nothing else needs to be transferred (data regenerates byte-identically; checksum-verified).
- **Next (on the PC):** HANDOFF steps 1-5: env, download, data + checksum, tests, smoke test, `bench.py` -> feasibility gate + choose one precision for all runs -> `make_configs.py` -> commit -> `start_all.py`.
- Schedule: at Mac speed the plan needed ~61 h with buffer; the latest start for that was Tue Dec 1 01:00. A faster GPU moves that later; re-plan in `COMPUTE_PLAN.md` from the PC benchmark.

## Status before handoff (2026-11-30 14:10 PST, superseded)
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
- [x] Same corpus revision and split for every run; tokenizers trained on the training split only. Evidence: dataset rev `c92ab16b` + split seed 1234 (`METHODS_FACTS.md`, `data/processed/split_stats.json`); `test_split_is_disjoint_and_complete` passes; tokenizers trained from the train split (`src/tokenizer_train.py`).
- [x] Both tokenizers have 16,384 vocab and identical normalizer, pre-tokenizer and special tokens. Evidence: `results/tokenizer_stats.md` (16384 / 16384); `test_tokenizers_identical_except_model_type`, `test_tokenizer_no_unk` pass (29/29 tests, 2026-12-01).
- [x] Student architecture and parameter count identical across all four cells. Evidence: `runs/*/config_resolved.json` `params` = 27,566,080 total / 18,915,328 non-embedding for all 16 students (seeds 0–3); teachers 98,032,128.
- [x] Words seen per run = plan (5 epochs); teacher + student ≤ 100M. Evidence: `final/meta.json` words_seen BPE 48,975,087, Unigram 48,972,436 for every run (n_epochs=5); distilled runs `teacher_words` = same, total 97.95M / 97.94M < 100M.
- [x] Same data order, seeds and hyperparameters across cells; only tokenizer and condition differ. Evidence: all student configs lr 6e-4, batch 16x512, 5 epochs, amp=none, seeds 0/1/2/3, git_dirty=False; `git diff 17aa6fd HEAD -- src scripts configs tests` touches only the eval wrapper and the run plan (`METHODS_FACTS.md`); `test_epoch_stream_deterministic_and_word_exact` passes.
- [x] Distillation uses α=0.5, T=2, a frozen teacher and a matching tokenizer. Evidence: c/d configs alpha=0.5, temperature=2.0; teacher_path `runs/teacher_bpe/final` for c, `runs/teacher_unigram/final` for d; `src/train.py:231-233` (eval + requires_grad False), `:315` no_grad; KL tests pass.
- [x] Checkpoint schedule followed. Evidence: 13 `chck_*` folders + `final` (=chck_50M) in every one of the 18 `runs/*`; 14 fast-BLiMP results per run in `results/official/<run>/`; `test_checkpoint_schedule` passes.
- [x] All metrics from the official pipeline, plus bits per word and the frequency analysis. Evidence: `results/official/<run>/chck_50M/` has BLiMP, supplement, entity tracking, COMPS, reading for all 18 (FULL_EXTRA_DONE markers), AoA in `main/.../AoA_word/aoa_score.json`; `results/surprisal/`, `results/frequency_bins.csv`. EWoK not run (gated; `DECISIONS.md`).
- [x] Every reported number traces to a file in `results/`. Evidence: every number in `RESULTS_NOTES.md` cites its source table; `python -m src.analysis` and `notebooks/analysis.ipynb` regenerate all tables/figures from `results/` (re-run with 4 seeds 2026-12-01 ~20:50, exit 0).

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

