# METHODS FACTS

Bullet facts for the paper's methods section (no prose). Sources: files in parentheses.

## Data
- Dataset: `BabyLM-community/BabyLM-2026-Strict-Small` (detoxified 10M-word Strict-Small, BabyLM 2026), revision `c92ab16b4f08858304b0815706065b3354d8fc0a`, MIT license.
- Six sources: BNC spoken, CHILDES, Gutenberg, OpenSubtitles, Simple Wikipedia, Switchboard; 10,000,000 whitespace words total (Python `str.split()`).
- Documents: Simple Wiki articles (split at `= = = Title = = =`); other sources cut into consecutive-line pseudo-documents of >= 1,000 words. 23,103 documents. (`src/data.py`)
- Split: 2% of documents held out, seed 1234. Train 22,641 docs / 9,795,145 words; validation 462 docs / 204,855 words. Per-source counts in `data/processed/split_stats.json`.
- Word = whitespace-separated token of the training split. All budgets, LR schedules and checkpoints are in words.

## Tokenizers (`src/tokenizer_train.py`, `results/tokenizer_stats.md`)
- Library: Hugging Face `tokenizers` 0.23.3. Trained on the training split only (one document per training sequence).
- Vocab: 16,384 for both, including 5 special tokens `<unk>`(0) `<s>`(1) `</s>`(2) `<pad>`(3) `<mask>`(4).
- Identical for both (copied from the official BabyLM 2026 GPT-2 baseline tokenizer script):
  - Normalizer: prepend a space; NFKC; `\n` -> `\n `; ` *\n` -> `\n`.
  - Pre-tokenizer: (1) regex split isolating letter runs (with an optional leading non-letter char, e.g. a space), single digits, punctuation runs and whitespace/newlines; (2) byte-level mapping (GPT-2 byte-to-unicode, no prefix space added, no extra regex); (3) split into pieces of at most 24 byte-characters.
  - Merges/pieces never cross pre-token boundaries, so no token spans two words; spaces attach to the following word (`Ġword`).
  - Initial alphabet: all 256 byte symbols for both trainers, so `<unk>` never occurs.
  - Post-processor: `<s> … </s>`; decoder: byte-level + strip the prepended space.
- BPE: `BpeTrainer(vocab_size=16384)`: starts from the byte alphabet and repeatedly merges the most frequent adjacent pair of symbols inside pre-tokens until the vocabulary is full.
- Unigram: `UnigramTrainer(vocab_size=16384, shrinking_factor=0.75, max_piece_length=16, n_sub_iterations=2)`: builds a large seed vocabulary of frequent substrings of the pre-tokens (suffix-array based, max 16 chars), fits a unigram LM over segmentations with EM, and repeatedly prunes the 25% of pieces whose removal reduces corpus likelihood least, keeping all single byte symbols, until 16,384 remain. Encoding uses the Viterbi (most probable) segmentation. It does not simply keep the top-k most frequent types, and it splits at the same pre-token boundaries as BPE (whitespace/punctuation/digits).
- Fertility (tokens per word): BPE 1.4949 train / 1.5031 val; Unigram 1.8346 train / 1.8457 val. Train tokens: BPE 14,643,152; Unigram 17,970,177.
- Vocabulary overlap: 7,990 shared entries (Jaccard 0.322).

## Models (`src/model.py`)
- `GPT2LMHeadModel` (transformers 5.24.1), context 512, tied input/output embeddings, GELU (gelu_new), dropout 0.1 (resid/embd/attn), LayerNorm eps 1e-5, init N(0, 0.02) with GPT-2 scaled residual init, SDPA attention.
- Student: 6 layers, d=512, 8 heads, d_ff=2048. 27,566,080 parameters (18,915,328 non-embedding). Identical in all four cells.
- Teacher: 12 layers, d=768, 12 heads, d_ff=3072. 98,032,128 parameters (85,056,000 non-embedding). One per tokenizer, seed 0.

## Training (`src/train.py`, `configs/*.yaml`)
- 5 epochs over the training split for every model; exact words seen per run ≈ 48.97M (tail of each epoch's last incomplete 512-token block / 16-sequence batch dropped); recorded in `runs/<run>/config_resolved.json` and `final/meta.json`.
- Teacher + distilled student ≈ 97.9M words ≤ 100M (asserted in code).
- Data order: documents permuted per epoch with seed 4321+epoch (same for every run and both tokenizers), wrapped `<s> doc </s>`, concatenated, cut into 512-token blocks, block order shuffled with the same seed.
- Batch: 16 sequences × 512 tokens = 8,192 tokens per optimizer step (all models). Steps: BPE 8,965; Unigram 10,995 per run.
- Optimizer: AdamW, β1=0.9, β2=0.95, eps 1e-8, weight decay 0.1 on matrices (not biases/LayerNorm), gradient clipping 1.0.
- LR schedule (in words): linear warmup over the first 1M words, cosine decay to 10% of peak at the end of epoch 5.
- Peak LR: students 6e-4 (from the LR check below; `DECISIONS.md`); teachers 3e-4 (not tuned).
- LR sanity check (shared, same budget for both tokenizers): student peak LR ∈ {3e-4, 6e-4, 1.2e-3}, hard-label, seed 0, both tokenizers, 2.5M words on the full-run schedule, compared by held-out bits per word (`results/lr_check/`).
- Distillation: L = 0.5·CE + 0.5·T²·KL(softmax(z_T/T) ‖ softmax(z_S/T)), T=2; KL summed over the vocabulary, averaged over token positions; teacher frozen (eval mode, no dropout, no grad), same tokenizer.
- Precision: fp32 (`amp=none`, no TF32) on CUDA for all 18 runs; chosen as the most precise option that fit the deadline (`COMPUTE_PLAN.md`, PC section).
- Seeds: run seed (0, 1, 2, 3) sets initialization and dropout; data order fixed. Seed 3 was added after the first 14 runs finished (`DECISIONS.md`, 2026-12-01); 4 seeds per student cell, 16 students + 2 teachers = 18 runs.
- Checkpoints: 1M…10M words every 1M, 20M, 30M, 40M (fp16 safetensors), final after 5 epochs (fp32, `final/`, linked as `chck_50M`). All checkpoints kept on the PC (teachers and students; > 800 GB free, so the Mac-era teacher pruning never triggered).

## Hardware and wall time
- All 18 runs: one PC, NVIDIA GeForce RTX 5060 Ti 16 GB (compute capability 12.0, driver 610.88), Windows 11, Python 3.11.14, PyTorch 2.15.0+cu132, fp32. Runs sequential, one at a time (AoA eval of the previous run shared the GPU).
- Pipeline development, LR check and eval-pipeline validation were done earlier on a MacBook Pro M1 Pro (MPS, fp32); no Mac training run is used.
- Measured throughput (fp32, `results/bench_cuda.json`): hard student 40.2k tok/s, teacher 12.9k tok/s, distilled student 18.1k tok/s.
- Wall time per run (training only, `runs/<run>/final/meta.json` → `wall_time_s`): a (BPE hard) 0.52 / 0.55 / 0.58 h; b (Unigram hard) 0.68 / 0.71 / 0.71 h; c (BPE distill) 1.21 / 1.23 / 1.25 h; d (Unigram distill) 1.42 / 1.47 / 1.48 h (seeds 0/1/2); seed 3: a 0.51, b 0.72, c 1.24, d 1.48 h; teacher BPE 1.65 h; teacher Unigram 2.05 h. First 14 runs incl. critical evals: 17.1 h (Mon 30 Nov 17:22 – Tue 1 Dec 10:29 PST); seed 3: Tue 1 Dec 15:46 – 19:50 PST.
- Words / tokens seen per run (final meta): BPE 48,975,087 words / 73.44M tokens; Unigram 48,972,436 words / 90.07M tokens.
- Code: training code and configs identical for all 18 runs. `git diff 17aa6fd HEAD -- src scripts configs tests` touches only `src/eval_official.py` (reading run via runpy; entity tracking batch 8; per-task resume; all after training, scores unaffected: `DECISIONS.md`) and `scripts/orchestrate.py` (seed-3 runs added to the plan).

## Evaluation
- Official pipeline: `babylm-org/babylm-eval` commit `6f825c291e2c4c78ad33b1935fd64d45f52642dc` (strict track); eval data `BabyLM-community/BabyLM-2026-Strict-Evals` @ `8d52da9424a9ff30b9e8266c4f751aba9c504233`.
- Pipeline check: the official `BabyLM-2026-Baseline-GPT2-Strict-Small` gives BLiMP 65.23 and BLiMP supplement 57.25 through our wrapper, identical to the official README.
- Final models: BLiMP (filtered, 67 paradigms, 59,875 pairs; score = mean of per-paradigm accuracies), BLiMP supplement, entity tracking, COMPS, reading (self-paced/eye-tracking regression), AoA. EWoK not run (gated dataset; needs an HF account).
- Intermediate checkpoints: BLiMP fast + supplement fast (official fast sets), held-out bits per word, frequency-bin surprisal; AoA uses all checkpoints of a model.
- AoA (official; Chang & Bergen 2022): surprisal of 504 CDI words in up to 20 C4 contexts each at every checkpoint; sigmoid fit over log10(words); model AoA = point halfway between chance (n_subwords·ln V) and minimum surprisal; score compares model and child AoA (CDI). Fitted on our 14 checkpoints (1M–10M, 20M–50M).
- Bits per word: validation documents scored as `<s>`+tokens, 512-token windows with stride 256; total token surprisal (bits) / 204,855 whitespace words.
- Frequency bins (training-split counts of lowercased, punctuation-stripped word types): 0, 1–10, 11–100, 101–1k, >1k. Word surprisal = sum of its tokens' surprisals.
- Statistics: paired bootstrap over BLiMP items, stratified by paradigm, 2,000 resamples, 95% percentile CIs; plus mean ± sd across seeds.
