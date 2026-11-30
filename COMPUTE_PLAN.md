# COMPUTE PLAN

Written 2026-11-30 14:05 PST. Feasibility gate (CLAUDE.md section 3): **PASS** (projected training end Thu 03 ~01:39, deadline Thu 03 23:59, with a 15% buffer and >= 10 h reserved at the end).

## Measured (MacBook Pro M1 Pro, 16 GB, PyTorch 2.15 MPS, fp32; `runs/_bench`, logs in `logs_setup/bench.log`)
| model | micro-batch | tokens/s | s/step (8,192 tok) | steps/run | hours/run |
|---|---|---|---|---|---|
| hard student, BPE | 16 | 11,247 | 0.728 | 8,965 | 1.81 |
| hard student, Unigram | 16 | 10,674 | 0.767 | 10,995 | 2.34 |
| teacher, BPE | 8 (x2 accum) | 3,521 | 2.33 | 8,965 | 5.79 |
| teacher, Unigram | 8 (x2 accum) | ~3,520 (scaled) | 2.33 | 10,995 | ~7.10 |
| distilled student, BPE | 8 (x2 accum) | 5,646 | 1.45 | 8,965 | 3.61 |
| distilled student, Unigram | 8 (x2 accum) | ~5,650 (scaled) | 1.45 | 10,995 | ~4.43 |
- fp16 autocast: same speed as fp32 (student 11,335 tok/s; teacher slower, 3,023); bf16: slower (8,519). So fp32 everywhere.
- Unigram runs have 22.6% more tokens for the same words (fertility 1.83 vs 1.49).
- Peak MPS memory: student mb16 9.3 GB, teacher mb8 10.8 GB, distill mb8 6.5 GB.

## Evaluation cost (measured)
- Official BLiMP filtered + supplement, final model: ~1.5 min (student), 3.5 min (98M baseline).
- Official fast BLiMP + supplement per checkpoint: ~25 s (student), 50 s (98M).
- Held-out bits/word + frequency bins per checkpoint: ~20-40 s.
- AoA (official): 64 s/checkpoint (student, MPS); 93 s on CPU alone; 148 s on CPU while training runs (training slows ~5%). **AoA runs on the CPU in parallel** (`scripts/aoa_worker.py`): ~35 min per student, ~2 h per teacher, off the GPU critical path.
- Entity tracking + COMPS (91k items) + reading: slow (> 10 min per student on MPS). Moved to a backfill phase after all training (`full_extra`).

## Schedule (sequential GPU; orchestrator `scripts/orchestrate.py`, started Mon 30 14:00)
GPU eval column = full BLiMP + supplement on the final model, plus for seed-0 students and teachers fast BLiMP + bits/word on all 14 checkpoints.

| # | run | train h (measured) | GPU eval h | with 15% buffer | projected start | projected end |
|---|---|---|---|---|---|---|
| 1 | a_bpe_hard_s0 | 1.80 | 0.25 | 2.36 | Mon 30 14:00 | Mon 30 16:21 |
| 2 | b_unigram_hard_s0 | 2.34 | 0.30 | 3.04 | Mon 30 16:21 | Mon 30 19:23 |
| 3 | teacher_bpe | 5.79 | 0.45 | 7.18 | Mon 30 19:23 | Tue 01 02:34 |
| 4 | teacher_unigram | 7.10 | 0.50 | 8.74 | Tue 01 02:34 | Tue 01 11:18 |
| 5 | c_bpe_distill_s0 | 3.61 | 0.25 | 4.44 | Tue 01 11:18 | Tue 01 15:44 |
| 6 | d_unigram_distill_s0 | 4.43 | 0.30 | 5.44 | Tue 01 15:44 | Tue 01 21:11 |
| 7 | a_bpe_hard_s1 | 1.80 | 0.05 | 2.13 | Tue 01 21:11 | Tue 01 23:18 |
| 8 | b_unigram_hard_s1 | 2.34 | 0.05 | 2.75 | Tue 01 23:18 | Wed 02 02:03 |
| 9 | c_bpe_distill_s1 | 3.61 | 0.05 | 4.21 | Wed 02 02:03 | Wed 02 06:16 |
| 10 | d_unigram_distill_s1 | 4.43 | 0.05 | 5.15 | Wed 02 06:16 | Wed 02 11:25 |
| 11 | a_bpe_hard_s2 | 1.80 | 0.05 | 2.13 | Wed 02 11:25 | Wed 02 13:33 |
| 12 | b_unigram_hard_s2 | 2.34 | 0.05 | 2.75 | Wed 02 13:33 | Wed 02 16:18 |
| 13 | c_bpe_distill_s2 | 3.61 | 0.05 | 4.21 | Wed 02 16:18 | Wed 02 20:30 |
| 14 | d_unigram_distill_s2 | 4.43 | 0.05 | 5.15 | Wed 02 20:30 | Thu 03 01:39 |

- Total with buffer: 59.7 h (raw 51.9 h). Projected end of training + critical evals: **Thu 03 01:39**.
- Backfill after that (GPU): entity tracking / COMPS / reading for 14 models (~8 h est.), then fast-BLiMP + bits/word for intermediate checkpoints of seeds 1-2 (~1.5 h). Projected end ≈ Thu 03 11:19.
- Reserved for final evaluation and analysis: from Thu 03 01:39 to the deadline Thu 03 23:59 = 22.3 h (>= 10 h required).
- AoA worker (CPU) finishes ~1 h after the last run.
- A 4th seed (12.8 h more) does not fit with the required reserve: not planned.

## Disk (`shutil.disk_usage`; guard in `orchestrate.disk_ok`, checked before every run)
- Measured sizes: student checkpoint 55 MB (fp16) / 110 MB (fp32 final); teacher 196 MB / 392 MB; optimizer state 0.35 GB (student) / 1.2 GB (teacher), deleted when a run finishes.
- All student checkpoints kept: 12 x (13 x 55 MB + 110 MB) = 9.9 GB.
- Teacher intermediate checkpoints (2.5 GB per teacher) are deleted after they have been evaluated (fast BLiMP, bits/word, AoA); final fp32 kept. Needed to stay inside the 20 GB free-space margin.
- Projected peak additional use 11.0 GB vs. allowed 13.4 GB (free 33.4 GB - 20 GB) at launch.

## Risks / mitigations
- Mac sleeping: orchestrator runs under `caffeinate -dimsu`; keep the laptop on power, lid open.
- Crash / reboot: everything resumes (`python scripts/orchestrate.py` again; `python scripts/aoa_worker.py` again).
- If the schedule slips by > 10 h: drop the backfill phases first, then seed 2 of the distilled cells (would need Lukas's approval: changes the 3-seed design).
