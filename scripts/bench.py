"""Throughput benchmark for the feasibility gate (CLAUDE.md section 3), any device.

    python scripts/bench.py                 # fp32 (amp=none) + tf32/bf16 if CUDA
Results: runs/_bench/<name>/train.log (BENCH lines) and results/bench_<device>.json.
"""
import json
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import best_device  # noqa: E402

dev = best_device()
amps = ["none", "tf32", "bf16"] if dev.type == "cuda" else ["none"]
# fake (random) teachers: speed does not depend on the weights
for kind in ["bpe", "unigram"]:
    out = ROOT / f"runs/_bench/fake_teacher_{kind}/final"
    if not (out / "meta.json").exists():
        subprocess.check_call([sys.executable, "-c", f"""
from pathlib import Path
from transformers import AutoTokenizer
from src.model import build_model
from src.train import save_checkpoint
tok = AutoTokenizer.from_pretrained('tokenizers/{kind}')
m = build_model('teacher', tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, seed=0, vocab_size=len(tok))
save_checkpoint(m, tok, Path(r'{out}'), {{'words_seen': 48_975_087, 'tokenizer': '{kind}'}}, 'float32')
"""], cwd=ROOT)

jobs = []
for amp in amps:
    for tok in ["bpe", "unigram"]:
        jobs += [
            (f"student_{tok}_{amp}", ["--role", "student", "--tokenizer", tok, "--micro_batch", "16"]),
            (f"teacher_{tok}_{amp}", ["--role", "teacher", "--tokenizer", tok, "--micro_batch", "8", "--lr", "3e-4"]),
            (f"distill_{tok}_{amp}", ["--role", "student", "--condition", "distill", "--tokenizer", tok, "--micro_batch", "8",
                                      "--teacher_path", f"runs/_bench/fake_teacher_{tok}/final"]),
        ]
results = []
for name, args in jobs:
    amp = name.rsplit("_", 1)[1]
    out = subprocess.run([sys.executable, "-m", "src.train", "--bench_steps", "30", "--run_name", f"bench_{name}",
                          "--amp", amp] + args, cwd=ROOT, capture_output=True, text=True)
    line = [l for l in out.stdout.splitlines() if l.startswith("{")]
    if not line:
        print(name, "FAILED\n", out.stdout[-2000:], out.stderr[-3000:])
        continue
    r = json.loads(line[-1])
    r["name"] = name
    results.append(r)
    print(f"{name:28} {r['tokens_per_s']:8.0f} tok/s  {r['projected_hours']:6.2f} h/run  mem {r['peak_mem_gb']}")
gpu = torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev)
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / f"results/bench_{dev.type}.json").write_text(json.dumps({"device": gpu, "results": results}, indent=2))
print("saved results/bench_%s.json" % dev.type)
