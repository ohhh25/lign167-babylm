# LIGN 167 Final Project: Agent Handoff

You are running Group 16's LIGN 167 final project (UCSD, Fall 2026, instructor Alex Warstadt) end to end: code, experiments, evaluation, results. The human contact is **Lukas**. Work autonomously, fix problems yourself, and stop only for the cases in Section 9.

**Hard deadline:** every training run, evaluation and result must be finished by **end of day Thursday, Dec 3, 2026 (Pacific time)**. The humans write the paper (due Dec 9) from your results.

Read this whole file, then `PROGRESS.md` (if it exists), then `docs/proposal_with_feedback.pdf` (our accepted proposal with the instructor's comments).

---

## 0. Ground rules (course policy)

The syllabus allows LLMs to write and debug project code, but the code must be reviewed and tested by the group. LLMs may **not** write sentences or paragraphs of the paper or slides, and all LLM use must be disclosed. Therefore:

- DO write: code, docstrings, comments, tests, configs, figures, tables, and terse factual bullet notes.
- DO NOT write: paper or presentation prose (abstract, introduction, discussion paragraphs, slide text).
- Keep `AI_USE_LOG.md` up to date (what you built or decided, by date) so the group can disclose it.
- Keep `REVIEW_GUIDE.md` listing what each file does and which functions a human must review.

---

## 1. Research questions and hypotheses

- **Main RQ:** Does the effectiveness of knowledge distillation depend on the subword tokenizer (BPE vs. Unigram) when training small LMs on the BabyLM Strict-Small data?
- **RQ1:** Does BPE vs. Unigram tokenization (fixed 16,384 vocab) change grammatical knowledge (BLiMP)?
- **RQ2:** Does distillation from an in-budget teacher improve the student, and does the gain differ by tokenizer?

**Instructor feedback to build in (agreed with the group):**

1. He wants a stronger hypothesis and doesn't expect big BLiMP differences. Add **H-word:** distillation improves *word learning* (the age-of-acquisition / AoA benchmark in the BabyLM eval pipeline), with a **larger benefit for low-frequency words**, because soft targets give training signal on every word type at every prediction.
2. **3+ seeds per student condition.**
3. **Split the word budget** so teacher + student together stay within 100M words: teacher 5 epochs, student 5 epochs.
4. **Use the latest BabyLM dataset.**
5. He asked how our Unigram tokenizer works ("split at whitespace/punctuation? keep top-k types?"). Document the exact normalization, pre-tokenization and training procedure of both tokenizers in `METHODS_FACTS.md`.

Out of scope: a character-level condition. Don't add it.

---

## 2. Fixed design (invariants: do not change without Lukas's approval)

| Item | Setting |
|---|---|
| Data | Latest official BabyLM 2026 Strict-Small detoxified 10M-word corpus (Hugging Face org `BabyLM-community`, collection `babylm-2026`). Record dataset name and revision hash. |
| Split | Fixed held-out validation split (~2% of documents, fixed seed). Train tokenizers and models on the training split only. |
| Word counting | Whitespace-separated words of the training split. All budgets, LR schedules and checkpoints are defined in words, not tokens. |
| Tokenizers | Hugging Face `tokenizers`: BPE and Unigram, vocab 16,384 including special tokens, trained on the training split. Normalizer, pre-tokenizer and special tokens identical across both; only the model type differs. Prefer a byte-level pre-tokenizer for both (no `<unk>`). If Unigram doesn't work with it, pick another shared pre-tokenizer and log why in `DECISIONS.md`. |
| Architecture | GPT-2 decoder (`GPT2LMHeadModel`), context length 512 tokens, tied embeddings, same init scheme. |
| Teacher | 12 layers, d=768, 12 heads, d_ff=3072 (~98M params at 16k vocab). One per tokenizer, seed 0, hard-label training. |
| Student | 6 layers, d=512, 8 heads, d_ff=2048 (~27M params). Record exact parameter counts. |
| Budget | Every model trains for 5 epochs over the training split (~50M words). Teacher + student ≤ 100M words. Hard-label students also get 5 epochs. Assert this in code. |
| Conditions | **Hard:** next-token cross-entropy, teacher forcing. **Distilled:** L = α·CE + (1−α)·T²·KL(softmax(z_T/T) ‖ softmax(z_S/T)), α=0.5, T=2, frozen teacher in eval mode, same tokenizer as the student. |
| Seeds | Students: seeds 0, 1, 2 in every cell (12 students). Add a 4th seed only if time clearly allows. |
| Data order | Same document order in every run (one fixed data-order seed). The run seed controls init and dropout. |
| Hyperparameters | Identical across all students: AdamW, warmup + cosine decay defined in words, same batch (tokens/step), same LR. Teachers may use their own LR. LR tuning budget is equal for every cell: by default, a short shared sanity check, then one LR for all students. Log it. |
| Checkpoints | Every 1M words up to 10M, then every 10M up to 50M, in HF format (`save_pretrained` plus tokenizer) so the eval pipeline can load them. |

Cell names: **a** = BPE hard, **b** = Unigram hard, **c** = BPE distilled, **d** = Unigram distilled.

---

## 3. Compute: feasibility gate (do this BEFORE any long run)

**Machine:** MacBook Pro, M1 Pro, 16 GB unified memory, PyTorch MPS. Run one training job at a time. Wrap long jobs in `caffeinate -dimsu` so the Mac doesn't sleep. Use `PYTORCH_ENABLE_MPS_FALLBACK=1` if an op is unsupported.

**Prior estimate (replace with measurements):** ~1.3–1.8 tokens per word, so 50M words ≈ 65–90M tokens per run. Using 6 × params × tokens:

- hard student ≈ 1.3e16 FLOPs
- teacher ≈ 4.7e16 FLOPs
- distilled student ≈ 1.3e16 plus a teacher forward pass ≈ 1.6e16

At an assumed 1.5–3 TFLOP/s effective on the M1 Pro, that's about 1.5–2.5 h per hard student, 4.5–9 h per teacher and 3–5 h per distilled student: roughly 35–65 h for the full plan, sequential, before evaluation. This is tight against the deadline.

**Procedure:**

1. Build the pipeline and run a tiny end-to-end smoke test: a few hundred steps of each model type, save a checkpoint, evaluate it.
2. Measure steady-state throughput (tokens/s) for the hard student, the teacher and the distilled student at the real batch size and sequence length. Also measure evaluation time per checkpoint.
3. Write `COMPUTE_PLAN.md`: measured numbers, every run with its projected start and end time, evaluation time, a 15% buffer, and at least 10 h reserved at the end for evaluation and analysis.
4. If the plan finishes before the deadline, proceed. If it doesn't, **STOP and report to Lukas** with the measurements, the shortfall, and concrete options with time estimates, for example:
   - Cache each teacher's outputs once per tokenizer (e.g., top-k logits, k≈64, renormalized), so the three distilled seeds don't each rerun the teacher. State the approximation.
   - Mixed precision on MPS, if numerically stable.
   - Offload runs: ready-to-run scripts or a Colab notebook so specific seeds run on Google Colab, teammates' laptops or UCSD DSMLP. Give the exact split of runs per machine. Results must use identical code and configs.
   - Shrinking the design (smaller teacher, fewer epochs, fewer seeds). This changes the invariants and needs approval.

**Run order**, so partial results are useful if time runs out:

1. Tokenizers, then hard students seed 0 (a, b). This validates the pipeline and gives first RQ1 numbers.
2. Teachers (BPE, Unigram).
3. Distilled students seed 0 (c, d).
4. All four cells, seed 1.
5. All four cells, seed 2.

Evaluate each run as soon as it finishes.

---

## 4. Evaluation

- **Official BabyLM 2026 evaluation pipeline.** Find it from babylm.github.io; it should be github.com/babylm-org/babylm-eval. Pin the commit. First check it reproduces sensible scores on the official baseline (`BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict-Small`).
- **Final models (12 students, 2 teachers):** the full zero-shot suite, including BLiMP (overall and per phenomenon, plus BLiMP supplement if present) and the AoA / word-learning benchmark. Confirm the AoA task exists and how it's scored, and log what you find.
- **Intermediate checkpoints:** BLiMP and AoA for every checkpoint of seed 0 in all four cells. Do all seeds if time allows.
- **Held-out bits per word** on the validation split: total token NLL in bits ÷ number of whitespace words. Per-token perplexity isn't comparable across tokenizers.
- **Frequency analysis for H-word (custom):**
  - Bin word types by training-split frequency, e.g., 1–10, 11–100, 101–1k and >1k occurrences.
  - For each model and checkpoint, compute the mean per-word surprisal on validation occurrences in each bin. A word's surprisal is the sum of its tokens' surprisals given the context.
  - Compare distilled vs. hard per bin, over training.
  - If the AoA task gives per-word results, also split them by frequency.

**Analysis:**

- Per-cell mean ± sd across seeds, with per-seed values listed.
- RQ1: a vs. b. RQ2: c − a and d − b. Main question: the interaction (d − b) − (c − a).
- 95% paired bootstrap CIs over BLiMP items (≥ 1,000 resamples), plus the spread across seeds.
- Per-phenomenon BLiMP gains, with agreement phenomena highlighted.
- Report teacher scores next to the gains. Each tokenizer has only one teacher, so a stronger teacher alone could create an interaction.

---

## 5. Repository layout

```
project/
  CLAUDE.md  PROGRESS.md  COMPUTE_PLAN.md  DECISIONS.md  AI_USE_LOG.md  REVIEW_GUIDE.md
  RESULTS_NOTES.md  METHODS_FACTS.md  README_SETUP.md  environment.yml  requirements.txt  .gitignore
  docs/proposal_with_feedback.pdf
  configs/        # one YAML per model/condition
  src/            # data, tokenizers, model, train, distill, eval, analysis modules
  scripts/        # run_all, resume, eval launchers
  tests/          # pytest
  tokenizers/     # trained tokenizer JSONs (committed)
  data/           # gitignored
  runs/           # gitignored: checkpoints, logs
  results/        # committed: CSV/JSON metrics, figures/
  notebooks/analysis.ipynb
```

---

## 6. Engineering requirements

- **Environment: use Lukas's existing local conda; do not install a new conda distribution.**
  - Find conda: try `conda` on PATH. If the VS Code shell hasn't initialized it, look for an existing install (e.g., `~/miniconda3`, `~/miniforge3`, `~/anaconda3`, `/opt/homebrew/Caskroom/miniforge`) and source its `etc/profile.d/conda.sh`.
  - Create a **new** environment for this project only: `conda create -n lign167-babylm python=3.11`. Never modify `base` or any other existing environment.
  - The env must be native Apple Silicon. Check that `python -c "import platform; print(platform.machine())"` prints `arm64`. If the conda install is x86_64 (Rosetta), MPS won't work: stop and ask Lukas (Section 9).
  - Install PyTorch and other packages inside the env with pip (`python -m pip install ...`). Install whatever you need from PyPI, Hugging Face and GitHub without asking. Verify `torch.backends.mps.is_available()` is `True`.
  - Run everything with the env's interpreter. For detached jobs, use `conda run -n lign167-babylm --no-capture-output python ...` or the env's absolute python path, so background runs don't depend on shell activation.
  - Record the environment in the repo: `environment.yml` (`conda env export --from-history`, plus a pip section) and `requirements.txt` (pinned `pip freeze`). Put the setup commands in `README_SETUP.md` so teammates or Colab can reproduce it.
- **Git:** local only. Run `git init`, commit at each milestone with clear messages, and never commit data or checkpoints. Do not push.
- **Resumable everything.** Long jobs run detached (nohup/background), logging to `runs/<run>/train.log`. Training resumes from the latest checkpoint, with optimizer, scheduler, RNG and data position restored. Your session may end at any time, so all state must live on disk.
- **Reproducibility.** Save each run's resolved config and the git commit hash in its run folder.
- **Logging:** loss, LR, words seen, tokens/s and wall time, as CSV/JSON.
- **Disk:** check free space at the start. At fp32, checkpoints come to ~20 GB for students and ~12 GB for teachers. If space is tight, store intermediate checkpoints in fp16 safetensors and keep the final ones in fp32.
- **Memory:** if a batch doesn't fit, use a smaller micro-batch with gradient accumulation, keeping tokens per optimizer step the same.
- **Tests (pytest) must pass before any long run:**
  - word counting
  - both tokenizers identical except the model type
  - distillation loss equals CE when α = 1
  - KL = 0 when the student equals the teacher
  - a tiny model overfits one batch
  - checkpoint save/load round-trip
  - the eval pipeline loads our checkpoint format

---

## 7. Self-checks

At every milestone, and before declaring done, tick this list in `PROGRESS.md` with evidence (file paths and numbers):

- [ ] Same corpus revision and split for every run; tokenizers trained on the training split only
- [ ] Both tokenizers have 16,384 vocab and identical normalizer, pre-tokenizer and special tokens
- [ ] Student architecture and parameter count identical across all four cells
- [ ] Words seen per run = plan (5 epochs); teacher + student ≤ 100M
- [ ] Same data order, seeds and hyperparameters across cells; only tokenizer and condition differ
- [ ] Distillation uses α=0.5, T=2, a frozen teacher and a matching tokenizer
- [ ] Checkpoint schedule followed
- [ ] All metrics from the official pipeline, plus bits per word and the frequency analysis
- [ ] Every reported number traces to a file in `results/`

**Sanity checks** (investigate any failure before continuing, and log in `DECISIONS.md`):

- Loss curves decrease.
- Final BLiMP is clearly above 50% and plausible next to the official baseline.
- Teachers beat students. If not, flag it, because distillation can't be judged.
- Seed variance looks reasonable.

---

## 8. Deliverables (definition of done)

1. Working, tested code, plus `REVIEW_GUIDE.md`. Map files to the proposal's owners so each person reviews their part: Vanessa → data, Xiuwen → tokenizers, Lukas → student model, Raymond → teacher model, Tracy → distillation, Kyle → evaluation.
2. All 14 models trained and evaluated, or the reduced plan Lukas approved.
3. `results/` tables (CSV and Markdown):
   - main cells × metrics (mean ± sd and per seed)
   - interaction estimate with CI
   - BLiMP per phenomenon
   - AoA / word-learning
   - frequency bins
   - teacher scores
   - tokenizer statistics: fertility (tokens per word) and example segmentations, including morphologically complex words
4. Figures (PNG and PDF, labeled axes, colorblind-safe):
   - BLiMP learning curves per cell
   - distillation gain per tokenizer, with CIs
   - interaction plot
   - per-phenomenon gains
   - surprisal by frequency bin over training, hard vs. distilled
   - AoA results
5. `notebooks/analysis.ipynb`, annotated with code comments, that regenerates every table and figure from `results/`.
6. `RESULTS_NOTES.md`: terse factual bullets only. Numbers, which direction each result points for each RQ and H-word, and caveats. No paragraphs.
7. `METHODS_FACTS.md`, as bullet facts:
   - dataset name, revision and split sizes
   - exact tokenizer settings, including how HF Unigram is trained and how text is pre-tokenized
   - model dimensions and parameter counts
   - optimizer, LR, batch size and sequence length
   - words and tokens seen per run
   - hardware and wall time per run
   - eval pipeline commit
8. `AI_USE_LOG.md`.

---

## 9. When to stop and ask Lukas (otherwise keep going)

Stop when:

- The feasibility gate fails (Section 3).
- You want to change any invariant in Section 2.
- An account or credential is needed (Hugging Face token, Colab, DSMLP).
- No usable conda install is found, or it isn't native arm64.
- Projected disk use exceeds free space minus 20 GB.
- The same error survives 3 genuinely different fix attempts.
- A result suggests a bug you can't explain, e.g., BLiMP near chance after full training.
- Projections show the Dec 3 deadline will be missed.

When you stop: add a **"BLOCKED: needs human"** entry at the top of `PROGRESS.md` with the problem, the options and your recommendation, then tell Lukas in the chat. Keep any unaffected runs going.

Fix everything else yourself and log it in `DECISIONS.md`: install errors, bugs, out-of-memory errors, MPS quirks, pipeline incompatibilities.

---

## 10. Progress log

Update `PROGRESS.md` after every milestone and every finished run:

- timestamp
- what finished
- what's running (PID, log path, ETA)
- what's next
- issues

At the start of every session: read this file and `PROGRESS.md`, check for running processes and resume.

---

## 11. Pointers

- BabyLM 2026 call for papers (rules in Section 4): https://arxiv.org/abs/2602.20092
- BabyLM guidelines and links to data and eval: https://babylm.github.io/guidelines.html
- Data collection: https://huggingface.co/collections/BabyLM-community/babylm-2026
- Official baseline code: https://github.com/babylm-org/babylm-baselines (`strict-gpt2`). Adapt its conventions.
- Official GPT-2 Strict-Small checkpoint, for sanity-checking the eval pipeline: https://huggingface.co/BabyLM-community/BabyLM-2026-Baseline-GPT2-Strict-Small
- Baby Llama, a reference distillation implementation: https://github.com/timinar/BabyLlama
