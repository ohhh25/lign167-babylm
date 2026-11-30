"""Generate configs/*.yaml for all 14 runs. Only tokenizer, condition, role and seed differ.

Student LR comes from the shared LR sanity check (see DECISIONS.md); teachers use their own LR.
"""
from pathlib import Path
import sys
import yaml

STUDENT_LR = float(sys.argv[1]) if len(sys.argv) > 1 else 6e-4
TEACHER_LR = float(sys.argv[2]) if len(sys.argv) > 2 else 3e-4
TOK = {"bpe": ("a", "c"), "unigram": ("b", "d")}
out = Path(__file__).resolve().parents[1] / "configs"
out.mkdir(exist_ok=True)
common = dict(batch_size=16, warmup_words=1_000_000, min_lr_ratio=0.1, weight_decay=0.1,
              betas=[0.9, 0.95], grad_clip=1.0, dropout=0.1, amp="none")
for tok, (hard, dist) in TOK.items():
    cfg = dict(run_name=f"teacher_{tok}", role="teacher", condition="hard", tokenizer=tok, seed=0,
               lr=TEACHER_LR, micro_batch=8, **common)
    (out / f"teacher_{tok}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    for seed in (0, 1, 2, 3):
        h = dict(run_name=f"{hard}_{tok}_hard_s{seed}", role="student", condition="hard", tokenizer=tok,
                 seed=seed, lr=STUDENT_LR, micro_batch=16, **common)
        d = dict(run_name=f"{dist}_{tok}_distill_s{seed}", role="student", condition="distill", tokenizer=tok,
                 seed=seed, lr=STUDENT_LR, micro_batch=8, alpha=0.5, temperature=2.0,
                 teacher_path=f"runs/teacher_{tok}/final", **common)
        (out / f"{h['run_name']}.yaml").write_text(yaml.safe_dump(h, sort_keys=False))
        (out / f"{d['run_name']}.yaml").write_text(yaml.safe_dump(d, sort_keys=False))
print("wrote configs with student lr", STUDENT_LR, "teacher lr", TEACHER_LR)
