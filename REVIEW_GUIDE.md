# Review guide

Course policy: LLM-written code must be reviewed and tested by the group. Each owner reviews the files
for their part (proposal roles). "Must review" = functions where a bug would silently change results.

Run the tests first: `python -m pytest -q tests` (all must pass).

| File | What it does | Owner | Must review |
|---|---|---|---|
| `src/common.py` | Constants shared by every run: dataset revision, seeds, vocab size, epochs, checkpoint schedule, the word-count definition; device choice; final-checkpoint resolution | everyone | `count_words`, `CHECKPOINT_WORDS`, budget constants, `resolve_ckpt` |
| `src/data.py` | Documents, 2% validation split, per-token word attribution, epoch streams (data order) | **Vanessa** | `build_documents`, `split_documents`, `words_per_token`, `EpochStream.blocks` |
| `src/tokenizer_train.py` | Trains BPE and Unigram with identical normalizer / pre-tokenizer / specials | **Xiuwen** | `shared_components`, `build_untrained` (trainer settings), `finalize` |
| `src/prepare.py` | Encodes splits; tokenizer statistics and example segmentations | Vanessa, Xiuwen | `main` |
| `src/model.py` | GPT-2 configs (student 6L/512, teacher 12L/768), parameter counting | **Lukas** (student), **Raymond** (teacher) | `SIZES`, `make_config`, `count_params` |
| `src/losses.py` | Cross-entropy and distillation loss (α·CE + (1−α)·T²·KL) | **Tracy** | `kl_loss`, `distill_loss` (direction of KL, T² scaling, averaging) |
| `src/train.py` | Resumable training loop; LR schedule in words; budget assertions; checkpoints; teacher loading for distillation | **Lukas**, Raymond, **Tracy** (distill branch) | `lr_at`, `plan_epochs`, the budget asserts in `train`, the micro-batch loop, checkpoint crossing logic, `save_checkpoint` |
| `src/eval_official.py` | Runs the official BabyLM pipeline on local checkpoints (revision → subfolder, fp32 load, CUDA/MPS) | **Kyle** | `_fix`, `resolve_revision_patch`, `aoa` (checkpoint list), `run_reading` (runpy), `full_extra` (entity tracking batch 8, per-task resume) |
| `src/eval_surprisal.py` | Held-out bits per word, word surprisal by training-frequency bin | **Kyle** | `build_windows`, `token_surprisals`, `evaluate_checkpoint`, `type_key` |
| `src/analysis.py` | Tables, bootstrap CIs, figures | **Kyle** + everyone | `bootstrap_blimp`, `interaction_table`, `blimp_item_correct`, `aoa_word_table` |
| `scripts/orchestrate.py` | Runs all 14 trainings in order + GPU evals; resumable | Lukas | `PLAN`, `evals` |
| `scripts/aoa_worker.py` | AoA evaluation on CPU, in parallel with training | Kyle | — |
| `scripts/make_configs.py` | Writes `configs/*.yaml` (only tokenizer / condition / seed differ) | everyone | the shared hyperparameters |
| `scripts/lr_check.sh` | Shared student LR sanity check (ran on the Mac; record only) | Lukas | — |
| `scripts/bench.py`, `scripts/smoke_resume.py` | Throughput benchmark (feasibility gate); smoke + exact-resume test | — | — |
| `scripts/start_all.py`, `stop_all.py`, `status.py` | Start/pause/inspect everything, any OS | — | — |
| `scripts/download.py`, `scripts/verify_data.py` | Pinned downloads; data checksum check against `data_checksums.json` | Vanessa | `verify_data.compute` |
| `tests/test_pipeline.py` | Pytest suite (word counting, tokenizer identity, losses, overfit, checkpoint round-trip, eval loading, windows) | everyone | that the tests actually test what they claim |
| `notebooks/analysis.ipynb` | Regenerates all tables/figures from `results/` | Kyle | — |

Suggested review checks
- Vanessa: open `data/processed/split_stats.json`; confirm no validation doc appears in `train.jsonl`; confirm `EpochStream` gives the same document order for both tokenizers (`test_epoch_stream_deterministic_and_word_exact`).
- Xiuwen: `results/tokenizer_stats.md` (fertility, segmentations); `test_tokenizers_identical_except_model_type`.
- Lukas/Raymond: `runs/<run>/config_resolved.json` (params, words per epoch, total words), `metrics.csv` loss curves.
- Tracy: `losses.py` against Hinton et al. (2015) / Baby Llama; `test_kl_matches_manual`.
- Kyle: `results/official/_baseline/...` reproduces the official baseline (BLiMP 65.23, supplement 57.25).
