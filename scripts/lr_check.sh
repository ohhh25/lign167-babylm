#!/bin/bash
# Shared LR sanity check for students (CLAUDE.md section 2): same budget for both tokenizers.
# Each run uses the full-run schedule (1M-word warmup, cosine over 5 epochs) and stops at 2.5M words.
cd "$(dirname "$0")/.." || exit 1
PY=~/anaconda3/envs/lign167-babylm/bin/python
export PYTORCH_ENABLE_MPS_FALLBACK=1
for lr in 3e-4 6e-4 1.2e-3; do
  for tok in bpe unigram; do
    name=lrcheck_${tok}_lr${lr}
    $PY -m src.train --run_name $name --role student --tokenizer $tok --lr $lr --stop_at_words 2500000 --log_every 50
    $PY -c "
import json; from pathlib import Path
from src.eval_surprisal import evaluate_checkpoint
r = evaluate_checkpoint(Path('runs/$name/stop'), '$tok')
r['lr'] = $lr; r['tokenizer'] = '$tok'
Path('results/lr_check').mkdir(parents=True, exist_ok=True)
Path('results/lr_check/$name.json').write_text(json.dumps(r, indent=2))
print('LRCHECK', '$tok', $lr, 'bpw', r['bits_per_word'])
"
  done
done
echo LRCHECK_DONE
