# RESULTS NOTES

Terse factual bullets only (no prose). All numbers: 3 seeds per cell, final model (5 epochs, ~49M words), mean ± sd across seeds unless noted. Sources in parentheses.

## Main cells (`results/main_cells_summary.md`, `results/main_per_run.md`)
| cell | BLiMP | supplement | entity tr. | COMPS | eye-track | self-paced | bits/word |
|---|---|---|---|---|---|---|---|
| a BPE hard | 64.69 ± 0.45 | 58.55 ± 0.35 | 19.58 ± 0.51 | 51.63 ± 0.13 | 8.82 ± 0.51 | 2.75 ± 0.32 | 7.347 ± 0.004 |
| b Unigram hard | 65.90 ± 0.41 | 59.04 ± 0.92 | 19.69 ± 0.23 | 52.08 ± 0.10 | 4.36 ± 0.64 | 1.39 ± 0.16 | 7.355 ± 0.015 |
| c BPE distilled | 65.50 ± 0.27 | 60.42 ± 0.44 | 19.71 ± 0.57 | 51.34 ± 0.23 | 9.83 ± 0.07 | 2.89 ± 0.06 | 7.244 ± 0.007 |
| d Unigram distilled | 66.66 ± 0.32 | 57.88 ± 1.22 | 19.12 ± 0.30 | 51.91 ± 0.20 | 4.70 ± 0.16 | 1.32 ± 0.12 | 7.267 ± 0.004 |
| teacher BPE (1 seed) | 66.37 | 60.88 | 17.92 | 51.35 | 10.02 | 3.23 | 7.140 |
| teacher Unigram (1 seed) | 67.31 | 58.16 | 17.43 | 51.57 | 4.31 | 1.21 | 7.122 |

- Official baseline (`BabyLM-2026-Baseline-GPT2-Strict-Small`, 98M params): BLiMP 65.23, supplement 57.25. All cells are in the same range.

## BLiMP contrasts (`results/interaction.md`; 95% CI = paired item bootstrap stratified by paradigm, 2,000 resamples, pooled over seeds)
- RQ1, Unigram − BPE (hard, b − a): **+1.22** [0.99, 1.46]; per seed +1.47 / +1.91 / +0.27 (seed sd 0.85).
- RQ2, distillation gain BPE (c − a): **+0.81** [0.63, 1.00]; per seed +0.61 / +1.30 / +0.53.
- RQ2, distillation gain Unigram (d − b): **+0.75** [0.57, 0.93]; per seed +0.31 / +0.80 / +1.14.
- Main RQ, interaction (d − b) − (c − a): **−0.06** [−0.32, 0.19]; per seed −0.30 / −0.50 / +0.61. CI includes 0, so there is no evidence that the distillation gain depends on the tokenizer.
- Direction: RQ1 favors Unigram on BLiMP. RQ2: distillation helps BLiMP under both tokenizers by about the same amount. Main RQ: null.
- The item CIs ignore seed variance; the seed sd of every contrast (0.4–0.8) is similar to or larger than the effects. Only 3 seeds.
- Per phenomenon: `results/blimp_per_phenomenon.csv`, `results/blimp_per_phenomenon_terms.md`, `results/figures/blimp_phenomenon_gains.*`.

## Other benchmarks (direction only)
- Supplement: distillation +1.87 for BPE (c − a) but −1.16 for Unigram (d − b); the Unigram cells have the largest seed sd (0.9–1.2).
- Entity tracking: about 19–20 for all cells; the teachers are lower (17.4–17.9). No clear cell effect.
- COMPS: about 51–52 (near chance) for every model.
- Reading (eye-tracking / self-paced): the Unigram models score about half of the BPE models, teachers included (4.3 vs 10.0 eye-tracking). Distillation raises BPE eye-tracking (8.82 → 9.83).
- Bits per word: distillation lowers bpw by 0.103 (BPE) and 0.088 (Unigram). Hard BPE ≈ hard Unigram (7.347 vs 7.355).

## H-word: word learning, by frequency
- Official AoA score (`aoa` column): 0.000 for every model except c_s0 (−0.130). The metric returns 0 when its correlation has p > 0.1 (`external/babylm-eval/strict/evaluation_pipeline/utils.py:347`), so the official score cannot separate the cells (`DECISIONS.md`).
- Per-word sigmoid AoA (`results/aoa_per_word.csv`, 485 CDI words): the fit is undefined (NaN) for 52–58% of words per cell. On words fitted in both cells (seed-mean AoA, log10 words): distillation makes AoA earlier by 0.12 (BPE, n=234) and 0.04 (Unigram, n=225).
- AoA gain by training-frequency bin, BPE: 1–10 +0.01 (n=5), 11–100 +0.04 (26), 101–1k +0.13 (135), >1k +0.15 (68). Unigram: +0.09 (1), +0.03 (10), +0.05 (145), +0.03 (69). So AoA shows no larger benefit for rare words, and the CDI list has almost no rare words.
- Held-out word surprisal (bits per word occurrence, final model, `results/frequency_bins.csv`, `results/frequency_bins_final.md`); distillation gain = hard − distilled:

| train freq bin | occurrences | BPE gain (a − c) | Unigram gain (b − d) |
|---|---|---|---|
| 0 (unseen) | 2,489 | **0.79** (2.7%) | **0.45** (1.6%) |
| 1–10 | 4,768 | 0.36 (1.6%) | 0.17 (0.8%) |
| 11–100 | 12,508 | 0.10 (0.6%) | 0.08 (0.5%) |
| 101–1k | 28,904 | 0.12 (1.1%) | 0.11 (1.0%) |
| >1k | 152,768 | 0.08 (1.5%) | 0.08 (1.5%) |

- Seed sd of each bin mean is ≤ 0.16 bits (unseen), ≤ 0.10 (1–10), ≤ 0.06 elsewhere.
- Direction: in absolute bits, the distillation gain is largest for unseen and rare words (supports H-word), and larger under BPE than Unigram. In relative terms the pattern holds only for unseen words (BPE 2.7%, Unigram 1.6%, vs about 1.5% for >1k), so part of the absolute pattern is that rare words simply have higher surprisal.
- Over training: `results/figures/surprisal_by_frequency_bin.*`, `results/figures/surprisal_gain_by_frequency_bin.*`, `results/learning_curves.csv`.

## Sanity checks
- Held-out bpw decreases monotonically over checkpoints for all 14 runs (about 11.3 → 7.1–7.4) (`results/learning_curves.csv`, `results/figures/learning_curve_bits_per_word.*`).
- BLiMP well above 50% for every model, and in the range of the official baseline (65.23).
- Teachers beat their students on BLiMP (66.37 vs 65.50 BPE; 67.31 vs 66.66 Unigram) and on bpw. Exceptions: teacher_unigram supplement 58.16 is below b (59.04); both teachers are lower on entity tracking (`DECISIONS.md`).
- Seed sd: BLiMP 0.27–0.45; supplement up to 1.22 (Unigram); bpw ≤ 0.015.

## Caveats
- One teacher per tokenizer (seed 0), so teacher-seed variance is not covered.
- The teachers are only slightly better than the students (BLiMP +0.9 / +0.7), so there is a small margin for distillation.
- 3 seeds per cell; the interaction's seed sd (0.59) is about 10× the estimate.
- The official AoA score is at its floor; H-word rests on per-word AoA and frequency-bin surprisal, which are our own analyses on top of the official outputs.
- EWoK not run (gated dataset).
- Entity tracking ran at batch size 8 (score identical to batch 64 on a_bpe_hard_s0; `DECISIONS.md`).
- Hardware/precision: all 14 runs fp32 on one RTX 5060 Ti (`METHODS_FACTS.md`).
