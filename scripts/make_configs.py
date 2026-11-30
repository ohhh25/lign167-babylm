"""Generate configs/*.yaml for all 14 runs. Only tokenizer, condition, role and seed differ.

Student LR comes from the shared LR sanity check (see DECISIONS.md); teachers use their own LR.
"""
from pathlib import Path
import sys
import yaml

import argparse
ap = argparse.ArgumentParser()
ap.add_argument("student_lr", nargs="?", type=float, default=6e-4)   # from the shared LR check (DECISIONS.md)
ap.add_argument("teacher_lr", nargs="?", type=float, default=3e-4)
# micro-batches only change memory use (gradient accumulation keeps 16 x 512 tokens per step)
ap.add_argument("--student_mb", type=int, default=16)
ap.add_argument("--distill_mb", type=int, default=8)
ap.add_argument("--teacher_mb", type=int, default=8)
ap.add_argument("--amp", default="none", choices=["none", "tf32", "fp16", "bf16"],
                help="precision; must be the same for ALL runs (decide once from scripts/bench.py)")
A = ap.parse_args()
STUDENT_LR, TEACHER_LR = A.student_lr, A.teacher_lr
TOK = {"bpe": ("a", "c"), "unigram": ("b", "d")}
out = Path(__file__).resolve().parents[1] / "configs"
out.mkdir(exist_ok=True)
common = dict(batch_size=16, warmup_words=1_000_000, min_lr_ratio=0.1, weight_decay=0.1,
              betas=[0.9, 0.95], grad_clip=1.0, dropout=0.1, amp=A.amp)
for tok, (hard, dist) in TOK.items():
    cfg = dict(run_name=f"teacher_{tok}", role="teacher", condition="hard", tokenizer=tok, seed=0,
               lr=TEACHER_LR, micro_batch=A.teacher_mb, **common)
    (out / f"teacher_{tok}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for seed in (0, 1, 2, 3):
        h = dict(run_name=f"{hard}_{tok}_hard_s{seed}", role="student", condition="hard", tokenizer=tok,
                 seed=seed, lr=STUDENT_LR, micro_batch=A.student_mb, **common)
        d = dict(run_name=f"{dist}_{tok}_distill_s{seed}", role="student", condition="distill", tokenizer=tok,
                 seed=seed, lr=STUDENT_LR, micro_batch=A.distill_mb, alpha=0.5, temperature=2.0,
                 teacher_path=f"runs/teacher_{tok}/final", **common)
        (out / f"{h['run_name']}.yaml").write_text(yaml.safe_dump(h, sort_keys=False))
        (out / f"{d['run_name']}.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
print("wrote configs: student lr", STUDENT_LR, "teacher lr", TEACHER_LR, "amp", A.amp, "mb", A.student_mb, A.distill_mb, A.teacher_mb)
