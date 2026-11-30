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
