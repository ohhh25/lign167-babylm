# DECISIONS

Terse log of design choices, fixes and deviations. Newest at the bottom of each section.

## Setup / environment
- 2026-11-30: Disk was 13.8 GB free (below the §9 margin). With Lukas's approval: cleared `~/Library/Caches`; `conda clean --all` freed 0 B (pkgs hard-linked into envs); deleted `~/.android`, `~/.gradle` (Lukas's choice: "full schedule, delete Android caches"). Free after env install + data: 39.2 GB.
- Env `lign167-babylm` (python 3.11, torch 2.15.0, transformers 5.24.1, tokenizers 0.23.3), native arm64, MPS available.

## Data
- Corpus: `BabyLM-community/BabyLM-2026-Strict-Small` @ `c92ab16b4f08858304b0815706065b3354d8fc0a` (10,000,000 whitespace words by Python `str.split()`; `wc -w` says 10,000,079 because it doesn't treat some Unicode spaces as separators).
- Documents: files have no document markers except Simple Wiki (`= = = Title = = =` headers), so Simple Wiki = 1 article per document; the other five files are cut into consecutive-line pseudo-documents of >= 1,000 words (never splitting a line). 23,103 documents.
- Validation split: 2% of documents (462 docs, 204,855 words), `SPLIT_SEED=1234`. Training split: 22,641 docs, 9,795,145 words. Switchboard (25 docs) happens to get 0 validation docs.
- Training stream per epoch: documents permuted with `DATA_ORDER_SEED+epoch` (identical for all runs and both tokenizers), each wrapped as `<s> doc </s>`, concatenated, cut into 512-token blocks (tail < 512 tokens dropped), block order shuffled with the same seed; the last incomplete batch (< 16 blocks) of each epoch is dropped. Words actually trained on are counted exactly (≈48.97M per run over 5 epochs).
- Word attribution: each whitespace word is counted at the token containing its first character, so words seen = exact whitespace words covered by the trained tokens.

## Tokenizers
- Normalizer, pre-tokenizer, post-processor, decoder and special tokens copied from the official BabyLM 2026 GPT-2 baseline tokenizer script (byte-level, custom split regex, max 24 byte-chars per pre-token). Only the model/trainer differs. Byte-level works for Unigram (no fallback needed): both trainers get the 256-symbol ByteLevel alphabet as `initial_alphabet`, so `<unk>` is never produced.
- Both vocabularies are exactly 16,384 (incl. 5 specials `<unk> <s> </s> <pad> <mask>`, ids 0-4, same as the baseline).
- Fertility: BPE 1.49 tok/word, Unigram 1.83 tok/word (train). Consequence: with budgets in words, Unigram runs see ~23% more tokens/optimizer steps and cost ~23-30% more compute.

## Model / training
- Student 27,566,080 params; teacher 98,032,128 params (tied embeddings counted once).
- Batch = 16 x 512 = 8,192 tokens per optimizer step for every model (baseline uses 16 x 512).
- AdamW (β=0.9/0.95, eps 1e-8, wd 0.1 on ≥2-D weights only), grad clip 1.0, dropout 0.1, warmup 1M words linear, cosine decay to 10% of peak at the end of the 5th epoch.
- fp32 on MPS. Benchmarked fp16/bf16 autocast: no speedup on M1 (fp16 ≈ fp32, bf16 slower), so no mixed precision.
- Final checkpoint saved as `final/` (fp32) after exactly 5 epochs (≈48.97M words, not 50M); symlink `chck_50M -> final` so the official pipeline finds it. Intermediate checkpoints (1M..10M, 20M, 30M, 40M) are fp16 safetensors; evaluation loads them as fp32.

## Evaluation
- Official pipeline: `babylm-org/babylm-eval` @ `6f825c291e2c4c78ad33b1935fd64d45f52642dc`, eval data `BabyLM-community/BabyLM-2026-Strict-Evals` @ `8d52da9424a9ff30b9e8266c4f751aba9c504233`.
- `src/eval_official.py` wraps it without changing scoring code: maps `revision=chck_XM` to the local folder `run/chck_XM`, loads weights as fp32, runs on MPS instead of CPU (pipeline only knows cuda/cpu).
- AoA: the official strict-small checkpoint list goes to 100M words; our models have 1M..10M, 20M..50M, so AoA is fitted on those 14 checkpoints (same set for every model).

## LR sanity check (2026-11-30, `results/lr_check/*.json`, `scripts/lr_check.sh`)
- Shared, equal budget for both tokenizers: hard student, seed 0, peak LR {3e-4, 6e-4, 1.2e-3}, full-run schedule, stopped at 2.5M words; held-out bits/word:
  - 3e-4: BPE 10.557, Unigram 10.635 (mean 10.596)
  - 6e-4: BPE 10.398, Unigram 10.478 (mean 10.438)  <- chosen
  - 1.2e-3: BPE 10.378, Unigram 10.513 (mean 10.446)
- Rule: lowest mean over the two tokenizers. 6e-4 for all 12 students (hard and distilled). Teachers: 3e-4, not tuned (CLAUDE.md allows teacher-specific LR; standard for 12-layer GPT-2 at an 8k-token batch).

## Run-time decisions (2026-11-30)
- Micro-batch: hard students 16 (no accumulation); distilled students 8 x 2 accumulation (teacher + student logits); teachers 8 x 2. Tokens per optimizer step are identical (8,192); the gradient is the same mean over the same 16 sequences.
- Full zero-shot suite split: BLiMP filtered + supplement right after each run (critical path); entity tracking, COMPS (91k items) and reading moved to a backfill phase after all training (each > 10 min per model on MPS).
- EWoK not evaluated: the full EWoK set is gated on HF (needs an account + terms acceptance) and `ewok_fast` is a password zip that the download step did not fetch. Can be added if Lukas provides an HF token (CLAUDE.md section 9: credentials).
- AoA runs on the CPU in parallel with GPU training (measured: ~5% training slowdown).
- Disk: free space hovered 30-34 GB (macOS swap grew 3.2 -> 6 GB under memory pressure). To respect "projected use <= free - 20 GB", teacher intermediate checkpoints are deleted once evaluated (AoA, fast BLiMP, bits/word all saved); every student checkpoint and both final teachers are kept. This is the mild form of Lukas's pre-approved fallback ("if still short, fall back to fewer checkpoints"). The orchestrator re-checks the projected peak before every run and stops (BLOCKED_disk) if it fails.
- Pipeline validated on the official baseline: BLiMP 65.23, supplement 57.25 (identical to the official README; `results/official/_baseline`). Fast BLiMP 65.36, fast supplement 59.60.
- Resume verified: a run stopped at 0.6M words and resumed matches an uninterrupted run (same losses to 4 decimals, max weight difference 2.4e-5 from MPS nondeterminism).

## Handoff to an NVIDIA PC (2026-11-30)
- Lukas paused the Mac (8 W charger, GPU throttled to ~1.5k tok/s) and moved all training to a groupmate's PC. Reason for running all 14 runs there: one machine + one precision for every cell (hardware/precision must not differ between cells).
- Carried over from the Mac: split, tokenizers, token caches (byte-identical, `scripts/verify_data.py` + `data_checksums.json`), student LR 6e-4 (shared LR check done on MPS fp32), teacher LR 3e-4, baseline validation of the eval pipeline.
- Precision on the PC: chosen once from `scripts/bench.py` (preference fp32 > tf32 > bf16, the most precise that fits the deadline) and used for all runs. To be logged here by whoever runs the gate.
- Windows: no symlinks needed (`common.resolve_ckpt` maps `chck_50M` -> `final/`); subprocesses run with `PYTHONUTF8=1`.
- AoA worker uses the GPU on CUDA machines (shared with training; light load) and the CPU on Macs; teacher intermediates are pruned only if free disk < 60 GB.
- Repo moved from local-only git to a private GitHub repo (Lukas's decision, 2026-11-30). CLAUDE.md itself was not edited (the agent is not permitted to edit its own instruction file); its Mac-specific setup and "git local only" lines are outdated for the PC, see HANDOFF.md.

## PC feasibility gate and precision (2026-11-30 17:30 PST)
- Machine: RTX 5060 Ti 16 GB, Windows 11, PyTorch 2.15.0+cu132 (the cu130 index has no 2.15.0 build; cu132 is the one that does). Python 3.11.14 venv `D:\envs\lign167-babylm` created with uv (no conda on this PC; HANDOFF allows a venv).
- Repo, venv, HF/uv caches on D: (C: had only 57 GB free, below HANDOFF's ~60 GB recommendation).
- `verify_data.py`: DATA IDENTICAL to reference. 29/29 tests pass. `smoke_resume.py`: SMOKE OK, resume max weight diff 2.0e-5.
- **Precision: fp32 (`amp=none`) for all 14 runs.** Most precise option; projected 19.4 h with 15% buffer (`COMPUTE_PLAN.md`, PC section), leaving ~59 h before the deadline. Micro-batches unchanged (16 / 8 / 8); peak memory 7.0 GB (teacher).
- Configs regenerated: `python scripts/make_configs.py 6e-4 3e-4 --amp none`.

## Sanity flag: teacher vs. student (2026-11-30 23:15 PST)
- teacher_unigram vs b_unigram_hard_s0: BLiMP filtered 67.31 vs 66.07, bpw 7.122 vs 7.372 (teacher better); BLiMP supplement 58.16 vs 59.07 (teacher 0.9 lower). Supplement is 5 small tasks, so this is within noise of a single seed; teacher still beats the student on the main metrics, so distillation can be judged. Report teacher scores next to gains (CLAUDE.md section 4). teacher_bpe beats its student on all three (66.37 / 60.88 / 7.140 vs 64.60 / 58.24 / 7.342).

## AoA score caveat (2026-12-01 09:10 PST)
- Official AoA score = Pearson r(model AoA, child CDI AoA), but `compute_curve_fitness` returns 0.0 when p > 0.1 (`external/babylm-eval/strict/evaluation_pipeline/utils.py:347`). Most of our models score exactly 0.000 (not significant); c_bpe_distill_s0 = -0.130 (significant, negative). This is the official metric's floor, not a pipeline bug.
- Consequence: the official AoA score barely discriminates between cells. For H-word, use the per-word model AoA (`results/aoa_per_word.csv`, `results/aoa_by_frequency.*`, official `compute_model_aoa`) and the frequency-bin surprisal (`results/frequency_bins*`), which `src/analysis.py` already produces.

## Backfill eval fixes (2026-12-01 12:10 PST)
- Reading eval crashed for every model: the official `evaluation_pipeline/reading/run.py` has no `main()` (all code under `if __name__ == "__main__"`), so `rr.main()` raised AttributeError. Fixed in `src/eval_official.py` by running it with `runpy.run_module(..., run_name="__main__")`. Never hit on the Mac (backfill phase not reached there).
- Entity tracking at batch 64 used 15.7 of 16.3 GB VRAM and spilled into shared system memory (Windows WDDM), ~59 s/batch, ~60-100 min per model. Batch 8: 5 GB, ~10 batches/s, ~90 s per model. Check: a_bpe_hard_s0 entity tracking at batch 8 vs batch 64 gives an identical `best_temperature_report.txt` (average 19.96; bs-64 copy kept in `runs/a_bpe_hard_s0/entity_tracking_bs64/`). All 14 models use batch 8 for entity tracking.
- `full_extra` now skips tasks whose official report already exists, so a restart doesn't redo finished tasks. Training is unaffected (all 14 runs finished before this change).

## 2026-12-01 15:45 PST: 4th seed per cell
- Approved by the user after all 14 runs finished (CLAUDE.md section 2: "only if time clearly allows"). Added `*_s3` (configs identical to s2 except seed) to `scripts/orchestrate.py` PLAN. Same machine, fp32, same code. Teachers unchanged (seed 0).
- Expected ~4.6 h training + evals, done ~Tue 01 21:30 PST; deadline Thu 03 23:59.
