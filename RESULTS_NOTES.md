# RESULTS NOTES

Terse factual bullets only (no prose). All numbers: 4 seeds per student cell (0–3; seed 3 added after the first 14 runs, `DECISIONS.md`), final model (5 epochs, ~49M words), mean ± sd across seeds unless noted. Sources in parentheses.

## Main cells (`results/main_cells_summary.md`, `results/main_per_run.md`, `results/teacher_scores.md`)
| cell | BLiMP | supplement | entity tr. | COMPS | eye-track | self-paced | bits/word |
|---|---|---|---|---|---|---|---|
| a BPE hard | 64.60 ± 0.41 | 59.02 ± 0.98 | 19.55 ± 0.42 | 51.58 ± 0.14 | 8.64 ± 0.55 | 2.76 ± 0.26 | 7.345 ± 0.005 |
| b Unigram hard | 65.83 ± 0.36 | 58.97 ± 0.77 | 19.43 ± 0.56 | 51.97 ± 0.24 | 4.58 ± 0.68 | 1.49 ± 0.24 | 7.356 ± 0.013 |
| c BPE distilled | 65.44 ± 0.26 | 60.30 ± 0.43 | 19.51 ± 0.62 | 51.33 ± 0.19 | 9.77 ± 0.12 | 2.96 ± 0.14 | 7.245 ± 0.006 |
| d Unigram distilled | 66.73 ± 0.30 | 58.19 ± 1.17 | 18.85 ± 0.60 | 51.86 ± 0.19 | 4.68 ± 0.14 | 1.30 ± 0.11 | 7.270 ± 0.005 |
| teacher BPE (1 seed) | 66.37 | 60.88 | 17.92 | 51.35 | 10.02 | 3.23 | 7.140 |
| teacher Unigram (1 seed) | 67.31 | 58.16 | 17.43 | 51.57 | 4.31 | 1.21 | 7.122 |

- Official baseline (`BabyLM-2026-Baseline-GPT2-Strict-Small`, 98M params): BLiMP 65.23, supplement 57.25. All cells are in the same range.

## BLiMP contrasts (`results/interaction.md`; 95% CI = paired item bootstrap stratified by paradigm, 2,000 resamples, pooled over seeds)
- RQ1, Unigram − BPE (hard, b − a): **+1.24** [1.03, 1.45]; per seed +1.47 / +1.91 / +0.27 / +1.29 (seed sd 0.69).
- RQ2, distillation gain BPE (c − a): **+0.84** [0.67, 1.00]; per seed +0.61 / +1.30 / +0.53 / +0.90 (sd 0.35).
- RQ2, distillation gain Unigram (d − b): **+0.90** [0.74, 1.07]; per seed +0.31 / +0.80 / +1.14 / +1.34 (sd 0.45).
- Main RQ, interaction (d − b) − (c − a): **+0.06** [−0.16, 0.29]; per seed −0.30 / −0.50 / +0.61 / +0.44 (sd 0.55). CI includes 0, so there is no evidence that the distillation gain depends on the tokenizer.
- 3-seed values for comparison: RQ1 +1.22, c − a +0.81, d − b +0.75, interaction −0.06 [−0.32, 0.19]. The interaction changed sign but stays within ±0.1 of 0.
- Direction: RQ1 favors Unigram on BLiMP; all 4 seeds are positive. RQ2: distillation helps BLiMP under both tokenizers, and all 8 per-seed gains are positive. Main RQ: null.
- The item CIs ignore seed variance; the seed sd of each contrast (0.35–0.69) is similar to or larger than the effects.
- Per phenomenon: `results/blimp_per_phenomenon.csv`, `results/blimp_per_phenomenon_terms.md`, `results/figures/blimp_phenomenon_gains.*`.

## Other benchmarks (direction only)
- Supplement: distillation +1.28 for BPE (c − a) but −0.78 for Unigram (d − b); seed sd 0.4–1.2 (a_s3 = 60.42 vs 58.2–58.9 for seeds 0–2).
- Entity tracking: about 19–20 for all cells (d lowest, 18.85); teachers are lower (17.4–17.9). No clear cell effect.
- COMPS: about 51–52 (near chance) for every model.
- Reading (eye-tracking / self-paced): the Unigram models score about half of the BPE models, teachers included (4.3 vs 10.0 eye-tracking). Distillation raises BPE eye-tracking (8.64 → 9.77) and lowers seed sd.
- Bits per word: distillation lowers bpw by 0.100 (BPE) and 0.086 (Unigram). Hard BPE ≈ hard Unigram (7.345 vs 7.356).

## H-word: word learning, by frequency
- Official AoA score (`aoa` column): 0.000 for every model except c_s0 (−0.130). The metric returns 0 when its correlation has p > 0.1 (`external/babylm-eval/strict/evaluation_pipeline/utils.py:347`), so the official score cannot separate the cells (`DECISIONS.md`).
- Per-word sigmoid AoA (`results/aoa_per_word.csv`, 485 CDI words): the fit is undefined (NaN) for 52–59% of words per cell. On words fitted in both cells (seed-mean AoA, log10 words): distillation makes AoA earlier by 0.14 (BPE, n=243) and 0.04 (Unigram, n=230).
- AoA gain by training-frequency bin, BPE: 1–10 +0.09 (n=5), 11–100 +0.05 (26), 101–1k +0.15 (140), >1k +0.16 (72). Unigram: +0.04 (1), +0.03 (10), +0.05 (148), +0.04 (71). So AoA shows no larger benefit for rare words, and the CDI list has almost no rare words.
- Held-out word surprisal (bits per word occurrence, final model, `results/frequency_bins.csv`, `results/frequency_bins_final.md`); distillation gain = hard − distilled:

| train freq bin | occurrences | BPE gain (a − c) | Unigram gain (b − d) |
|---|---|---|---|
| 0 (unseen) | 2,489 | **0.75** (2.6%) | **0.46** (1.6%) |
| 1–10 | 4,768 | 0.34 (1.5%) | 0.16 (0.7%) |
| 11–100 | 12,508 | 0.10 (0.6%) | 0.08 (0.5%) |
| 101–1k | 28,904 | 0.12 (1.1%) | 0.10 (1.0%) |
| >1k | 152,768 | 0.08 (1.5%) | 0.08 (1.5%) |

- Seed sd of each cell's bin mean: ≤ 0.23 bits (unseen), ≤ 0.28 (1–10), ≤ 0.05 elsewhere.
- Direction: in absolute bits, the distillation gain is largest for unseen and rare words (supports H-word), and larger under BPE than Unigram. In relative terms the pattern holds only for unseen words (BPE 2.6%, Unigram 1.6%, vs about 1.5% for >1k), so part of the absolute pattern is that rare words simply have higher surprisal.
- Over training: `results/figures/surprisal_by_frequency_bin.*`, `results/figures/surprisal_gain_by_frequency_bin.*`, `results/learning_curves.csv`.

## Sanity checks
- Held-out bpw decreases monotonically over checkpoints for all runs (about 11.3 → 7.1–7.4) (`results/learning_curves.csv`, `results/figures/learning_curve_bits_per_word.*`).
- BLiMP well above 50% for every model, and in the range of the official baseline (65.23).
- Teachers beat their students on BLiMP (66.37 vs 65.44 BPE; 67.31 vs 66.73 Unigram) and on bpw. Exceptions: teacher_unigram supplement 58.16 is below b (58.97); both teachers are lower on entity tracking (`DECISIONS.md`).
- Seed sd: BLiMP 0.26–0.41; supplement up to 1.17; bpw ≤ 0.013.

## Caveats
- One teacher per tokenizer (seed 0), so teacher-seed variance is not covered.
- The teachers are only slightly better than the students (BLiMP +0.9 / +0.6), so there is a small margin for distillation.
- 4 seeds per cell; the interaction's seed sd (0.55) is about 9× the estimate.
- Seed 3 was added after seeing the 3-seed results (it was a pre-planned option in CLAUDE.md, "only if time clearly allows"); 3-seed values are listed above.
- The official AoA score is at its floor; H-word rests on per-word AoA and frequency-bin surprisal, which are our own analyses on top of the official outputs.
- EWoK not run (gated dataset).
- Entity tracking ran at batch size 8 (score identical to batch 64 on a_bpe_hard_s0; `DECISIONS.md`).
- Hardware/precision: all 18 runs fp32 on one RTX 5060 Ti (`METHODS_FACTS.md`).
