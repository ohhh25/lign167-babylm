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
- Peak LR: students [TBD from LR check]; teachers 3e-4 (not tuned).
- LR sanity check (shared, same budget for both tokenizers): student peak LR ∈ {3e-4, 6e-4, 1.2e-3}, hard-label, seed 0, both tokenizers, 2.5M words on the full-run schedule, compared by held-out bits per word (`results/lr_check/`).
- Distillation: L = 0.5·CE + 0.5·T²·KL(softmax(z_T/T) ‖ softmax(z_S/T)), T=2; KL summed over the vocabulary, averaged over token positions; teacher frozen (eval mode, no dropout, no grad), same tokenizer.
- Precision: fp32 on Apple MPS (fp16/bf16 autocast gave no speedup on M1).
- Seeds: run seed (0, 1, 2) sets initialization and dropout; data order fixed.
- Checkpoints: 1M…10M words every 1M, 20M, 30M, 40M (fp16 safetensors), final after 5 epochs (fp32, `final/`, linked as `chck_50M`). Teacher intermediate checkpoints deleted after evaluation (disk); student checkpoints all kept.

## Hardware and wall time
- MacBook Pro M1 Pro (10-core CPU, 16-core GPU), 16 GB unified memory, PyTorch 2.15.0 MPS.
- Measured throughput (fp32): hard student BPE 11.2k tok/s (≈1.8 h/run), Unigram 10.7k tok/s (≈2.3 h); teacher BPE 3.5k tok/s (≈5.8 h); distilled student BPE 5.6k tok/s (≈3.6 h). Actual wall time per run: [`runs/<run>/final/meta.json` → `wall_time_s`].

## Evaluation
- Official pipeline: `babylm-org/babylm-eval` commit `6f825c291e2c4c78ad33b1935fd64d45f52642dc` (strict track); eval data `BabyLM-community/BabyLM-2026-Strict-Evals` @ `8d52da9424a9ff30b9e8266c4f751aba9c504233`.
- Pipeline check: the official `BabyLM-2026-Baseline-GPT2-Strict-Small` gives BLiMP 65.23 and BLiMP supplement 57.25 through our wrapper, identical to the official README.
- Final models: BLiMP (filtered, 67 paradigms, 59,875 pairs; score = mean of per-paradigm accuracies), BLiMP supplement, entity tracking, COMPS, reading (self-paced/eye-tracking regression), AoA. EWoK not run (gated dataset; needs an HF account).
- Intermediate checkpoints: BLiMP fast + supplement fast (official fast sets), held-out bits per word, frequency-bin surprisal; AoA uses all checkpoints of a model.
- AoA (official; Chang & Bergen 2022): surprisal of 504 CDI words in up to 20 C4 contexts each at every checkpoint; sigmoid fit over log10(words); model AoA = point halfway between chance (n_subwords·ln V) and minimum surprisal; score compares model and child AoA (CDI). Fitted on our 14 checkpoints (1M–10M, 20M–50M).
- Bits per word: validation documents scored as `<s>`+tokens, 512-token windows with stride 256; total token surprisal (bits) / 204,855 whitespace words.
- Frequency bins (training-split counts of lowercased, punctuation-stripped word types): 0, 1–10, 11–100, 101–1k, >1k. Word surprisal = sum of its tokens' surprisals.
- Statistics: paired bootstrap over BLiMP items, stratified by paradigm, 2,000 resamples, 95% percentile CIs; plus mean ± sd across seeds.
