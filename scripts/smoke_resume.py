"""Smoke test + exact-resume test on the current machine:  python scripts/smoke_resume.py
Trains 1.2M words straight, and 0.6M + resume to 1.2M; compares final weights; evaluates the 1M
checkpoint with the official fast BLiMP and bits/word."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "runs"
for n in ["_smoke_full", "_smoke_resume"]:
    shutil.rmtree(R / n, ignore_errors=True)
T = [sys.executable, "-m", "src.train", "--role", "student", "--tokenizer", "bpe", "--log_every", "20"]
subprocess.check_call(T + ["--run_name", "_smoke_full", "--stop_at_words", "1200000"], cwd=ROOT)
subprocess.check_call(T + ["--run_name", "_smoke_resume", "--stop_at_words", "600000"], cwd=ROOT)
subprocess.check_call(T + ["--run_name", "_smoke_resume", "--stop_at_words", "1200000"], cwd=ROOT)
from safetensors.torch import load_file  # noqa: E402
a = load_file(R / "_smoke_full/stop/model.safetensors")
b = load_file(R / "_smoke_resume/stop/model.safetensors")
md = max((a[k] - b[k]).abs().max().item() for k in a)
print("RESUME max |weight diff| =", md, "(0 or ~1e-5 from GPU nondeterminism is fine)")
subprocess.check_call([sys.executable, "-m", "src.eval_official", "fast", "--run", "runs/_smoke_full", "--revision", "chck_1M"], cwd=ROOT)
subprocess.check_call([sys.executable, "-m", "src.eval_surprisal", "--run", "runs/_smoke_full", "--revision", "chck_1M"], cwd=ROOT)
print("SMOKE OK")
