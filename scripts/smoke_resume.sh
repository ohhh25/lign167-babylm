#!/bin/bash
# Smoke test + exact-resume test. Compares weights of an uninterrupted run with a stopped+resumed run.
cd "$(dirname "$0")/.." || exit 1
PY=~/anaconda3/envs/lign167-babylm/bin/python
rm -rf runs/_smoke_full runs/_smoke_resume
$PY -m src.train --run_name _smoke_full --role student --tokenizer bpe --stop_at_words 1200000 --log_every 10
$PY -m src.train --run_name _smoke_resume --role student --tokenizer bpe --stop_at_words 600000 --log_every 10
$PY -m src.train --run_name _smoke_resume --role student --tokenizer bpe --stop_at_words 1200000 --log_every 10
$PY - <<'PYEOF'
from safetensors.torch import load_file
a = load_file("runs/_smoke_full/stop/model.safetensors"); b = load_file("runs/_smoke_resume/stop/model.safetensors")
md = max((a[k]-b[k]).abs().max().item() for k in a)
print("RESUME_MAX_ABS_DIFF", md, "IDENTICAL" if md == 0 else "")
PYEOF
echo SMOKE_DONE
