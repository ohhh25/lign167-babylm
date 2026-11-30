# Setup and reproduction

Tested on: MacBook Pro M1 Pro, 16 GB, macOS, PyTorch MPS. CUDA works too (the trainer uses MPS if available, else CPU; to use CUDA, change `device()` in `src/train.py`).

## 1. Environment
```bash
# with an existing (native arm64 on Apple Silicon) conda:
conda create -n lign167-babylm python=3.11 -y
conda activate lign167-babylm
python -m pip install -r requirements.txt          # exact pins
# or: conda env create -f environment.yml
python -c "import torch; print(torch.backends.mps.is_available())"
```

## 2. External code and data (not committed)
```bash
mkdir -p external && cd external
git clone https://github.com/babylm-org/babylm-eval.git && (cd babylm-eval && git checkout 6f825c291e2c4c78ad33b1935fd64d45f52642dc)
git clone https://github.com/babylm-org/babylm-baselines.git     # reference only
cd ..
python - <<'EOF'
from huggingface_hub import snapshot_download
snapshot_download("BabyLM-community/BabyLM-2026-Strict-Small", repo_type="dataset",
                  revision="c92ab16b4f08858304b0815706065b3354d8fc0a", local_dir="data/raw")
snapshot_download("BabyLM-community/BabyLM-2026-Strict-Evals", repo_type="dataset",
                  revision="8d52da9424a9ff30b9e8266c4f751aba9c504233", local_dir="external/babylm-eval/strict")
EOF
```

## 3. Data, tokenizers, tests
```bash
python -m src.data              # documents + 2% validation split -> data/processed/
python -m src.tokenizer_train   # tokenizers/bpe, tokenizers/unigram (committed already)
python -m src.prepare           # token caches + results/tokenizer_stats.*
python -m pytest -q tests
```

## 4. Training and evaluation
```bash
python scripts/make_configs.py <student_lr> <teacher_lr>      # configs/*.yaml
# everything, in the planned order, resumable:
nohup caffeinate -dimsu python scripts/orchestrate.py > runs/orchestrator.log 2>&1 &
nohup python scripts/aoa_worker.py > runs/aoa_worker.log 2>&1 &   # AoA on CPU, in parallel
# a single run (resumes automatically if runs/<name>/state/latest.pt exists):
python -m src.train --config configs/a_bpe_hard_s0.yaml
```
Distilled runs need `runs/teacher_<tok>/final` (copy it over if running on another machine).

### Running a subset of seeds on another machine (Colab / DSMLP / teammate laptop)
Same commit, same `requirements.txt`, same `data/processed/*.npz` (or regenerate with steps 2-3; output is deterministic). Run `python -m src.train --config configs/<run>.yaml`, then copy `runs/<run>/` back into `runs/`. Then evaluate with
`python -m src.eval_official full --run runs/<run>`, `python -m src.eval_surprisal --run runs/<run>` and `python -m src.eval_official aoa --run runs/<run>`.

## 5. Analysis
```bash
python -m src.analysis                       # all tables (results/*.csv|md) and figures (results/figures)
jupyter nbconvert --execute --to notebook --inplace notebooks/analysis.ipynb
```
