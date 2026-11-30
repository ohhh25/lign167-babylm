"""Resumable training loop for teachers, hard-label students and distilled students.

Owners to review: Lukas (student loop), Raymond (teacher runs), Tracy (distillation branch).

Usage:
    python -m src.train --config configs/a_bpe_hard_s0.yaml            # train / resume
    python -m src.train --config ... --bench_steps 30                  # throughput only, no saving

Everything is defined in whitespace words: the LR schedule (linear warmup, cosine decay) is a
function of words seen, checkpoints are written when the words-seen counter crosses each entry of
CHECKPOINT_WORDS, and the run ends after N_EPOCHS full passes over the training split.

State needed to resume (model, optimizer, RNG states, epoch, position within the epoch, counters)
is written atomically to runs/<run>/state/latest.pt every `state_every_min` minutes and at every
checkpoint. Re-running the same command resumes from it.
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from .common import (CHECKPOINT_WORDS, FINAL_ALIAS, MAX_WORDS_PER_MODEL, MAX_WORDS_TEACHER_PLUS_STUDENT,
                     N_EPOCHS, PROC_DIR, ROOT, RUNS_DIR, SEQ_LEN, TOK_DIR, best_device, ckpt_name)
from .data import EncodedSplit, EpochStream
from .losses import ce_loss, distill_loss
from .model import build_model, count_params

DEFAULTS = dict(
    role="student",            # student | teacher
    size=None,                 # defaults to role
    condition="hard",          # hard | distill
    tokenizer="bpe",           # bpe | unigram
    seed=0,
    lr=6e-4,
    min_lr_ratio=0.1,
    warmup_words=1_000_000,
    weight_decay=0.1,
    betas=[0.9, 0.95],
    grad_clip=1.0,
    dropout=0.1,
    batch_size=16,             # sequences per optimizer step (16 x 512 = 8192 tokens/step)
    micro_batch=16,            # sequences per forward pass (gradient accumulation if smaller)
    n_epochs=N_EPOCHS,
    alpha=0.5,
    temperature=2.0,
    teacher_path=None,         # for distill: path to teacher final checkpoint dir
    amp="none",                # none | tf32 | fp16 | bf16. Must be the SAME for every run of the study.
    intermediate_dtype="float16",  # dtype of intermediate checkpoints; final is always float32
    save_checkpoints=True,
    state_every_min=20,
    log_every=20,
)


# ----------------------------------------------------------------------------- utils
def device() -> torch.device:
    """CUDA > MPS > CPU; TRAIN_DEVICE env var overrides."""
    return best_device(os.environ.get("TRAIN_DEVICE"))


def sync(dev: torch.device) -> None:
    if dev.type == "cuda":
        torch.cuda.synchronize()
    elif dev.type == "mps":
        torch.mps.synchronize()


def peak_mem_gb(dev: torch.device):
    if dev.type == "cuda":
        return torch.cuda.max_memory_allocated() / 1e9
    if dev.type == "mps":
        return torch.mps.driver_allocated_memory() / 1e9
    return None


def lr_at(words: float, total_words: float, peak: float, warmup: float, min_ratio: float) -> float:
    """Linear warmup over `warmup` words, then cosine decay to min_ratio*peak at total_words."""
    if words < warmup:
        return peak * words / warmup
    prog = min(1.0, (words - warmup) / max(1.0, total_words - warmup))
    return peak * (min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * prog)))


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return "unknown"


def git_dirty() -> bool:
    try:
        out = subprocess.check_output(["git", "status", "--porcelain", "src", "configs"], cwd=ROOT, text=True)
        return bool(out.strip())
    except Exception:
        return True


def rng_state() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.backends.mps.is_available():
        st["mps"] = torch.mps.get_rng_state()
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    if "mps" in st and torch.backends.mps.is_available():
        torch.mps.set_rng_state(st["mps"])
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(st["cuda"])


def atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def make_optimizer(model, cfg):
    decay, no_decay = [], []
    seen = set()
    for n, p in model.named_parameters():
        if id(p) in seen or not p.requires_grad:
            continue
        seen.add(id(p))
        (decay if p.dim() >= 2 else no_decay).append(p)
    groups = [{"params": decay, "weight_decay": cfg["weight_decay"]},
              {"params": no_decay, "weight_decay": 0.0}]
    return torch.optim.AdamW(groups, lr=cfg["lr"], betas=tuple(cfg["betas"]), eps=1e-8)


def save_checkpoint(model, tokenizer, out_dir: Path, meta: dict, dtype: str) -> None:
    """HF-format checkpoint (save_pretrained + tokenizer + meta.json), written atomically."""
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        import shutil
        shutil.rmtree(tmp)
    tdtype = {"float16": torch.float16, "float32": torch.float32}[dtype]
    sd = {k: v.detach().to("cpu", tdtype) for k, v in model.state_dict().items()}
    model.save_pretrained(tmp, state_dict=sd, safe_serialization=True)
    tokenizer.save_pretrained(tmp)
    (tmp / "meta.json").write_text(json.dumps({**meta, "weights_dtype": dtype}, indent=2))
    if out_dir.exists():
        import shutil
        shutil.rmtree(out_dir)
    os.replace(tmp, out_dir)


# ----------------------------------------------------------------------------- main
def load_cfg(path: str | None, overrides: dict) -> dict:
    cfg = dict(DEFAULTS)
    if path:
        cfg.update(yaml.safe_load(Path(path).read_text()))
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg["size"] = cfg["size"] or cfg["role"]
    assert cfg["batch_size"] % cfg["micro_batch"] == 0
    return cfg


def plan_epochs(stream: EpochStream, n_epochs: int, batch_size: int):
    """Steps and words per epoch (incomplete final batch of each epoch is dropped)."""
    steps, words = [], []
    for e in range(n_epochs):
        _, w = stream.blocks(e)
        n = len(w) // batch_size
        steps.append(n)
        words.append(int(w[: n * batch_size].sum()))
    return steps, words


def train(cfg: dict, bench_steps: int = 0) -> dict:
    from transformers import AutoTokenizer, GPT2LMHeadModel

    run_dir = RUNS_DIR / cfg["run_name"] if not bench_steps else RUNS_DIR / "_bench" / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    state_dir = run_dir / "state"
    state_dir.mkdir(exist_ok=True)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[logging.FileHandler(run_dir / "train.log"), logging.StreamHandler(sys.stdout)],
                        force=True)
    log = logging.getLogger("train")
    dev = device()

    tok_kind = cfg["tokenizer"]
    hf_tok = AutoTokenizer.from_pretrained(TOK_DIR / tok_kind)
    bos, eos, pad = hf_tok.bos_token_id, hf_tok.eos_token_id, hf_tok.pad_token_id
    enc = EncodedSplit.load(PROC_DIR / f"train_{tok_kind}.npz")
    stream = EpochStream(enc, bos, eos, SEQ_LEN)
    steps_per_epoch, words_per_epoch = plan_epochs(stream, cfg["n_epochs"], cfg["batch_size"])
    total_words = sum(words_per_epoch)
    total_steps = sum(steps_per_epoch)

    # --- budget assertions (CLAUDE.md section 2)
    assert cfg["n_epochs"] == N_EPOCHS or bench_steps, "every model trains for exactly 5 epochs"
    assert total_words <= MAX_WORDS_PER_MODEL, total_words
    teacher_words = 0
    if cfg["condition"] == "distill":
        tmeta = json.loads((Path(cfg["teacher_path"]) / "meta.json").read_text())
        teacher_words = tmeta["words_seen"]
        assert tmeta["tokenizer"] == tok_kind, "teacher must use the student's tokenizer"
        assert teacher_words + total_words <= MAX_WORDS_TEACHER_PLUS_STUDENT, (teacher_words, total_words)

    # --- model / optimizer
    model = build_model(cfg["size"], bos, eos, pad, seed=cfg["seed"], vocab_size=len(hf_tok),
                        dropout=cfg["dropout"]).to(dev)
    opt = make_optimizer(model, cfg)
    params = count_params(model)

    teacher = None
    if cfg["condition"] == "distill":
        teacher = GPT2LMHeadModel.from_pretrained(cfg["teacher_path"], dtype=torch.float32).to(dev)
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)

    # --- resume
    st = {"epoch": 0, "step_in_epoch": 0, "global_step": 0, "words_seen": 0, "tokens_seen": 0,
          "saved": [], "wall_time": 0.0}
    latest = state_dir / "latest.pt"
    if latest.exists() and not bench_steps:
        ck = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        st = ck["progress"]
        set_rng_state(ck["rng"])
        log.info(f"RESUMED from {latest}: {st}")
    else:
        torch.manual_seed(cfg["seed"])  # dropout stream starts from the run seed (also seeds CUDA)
        if dev.type == "mps":
            torch.mps.manual_seed(cfg["seed"])
        resolved = {**cfg, "device": str(dev), "params": params, "total_words_planned": total_words,
                    "total_steps_planned": total_steps, "steps_per_epoch": steps_per_epoch,
                    "words_per_epoch": words_per_epoch, "teacher_words": teacher_words,
                    "git_commit": git_commit(), "git_dirty": git_dirty(),
                    "torch": torch.__version__,
                    "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else str(dev),
                    "platform": sys.platform}
        (run_dir / "config_resolved.json").write_text(json.dumps(resolved, indent=2))
        (run_dir / "git_commit.txt").write_text(resolved["git_commit"] + ("+dirty" if resolved["git_dirty"] else "") + "\n")
        log.info(f"NEW RUN {cfg['run_name']} params={params} total_words={total_words} "
                 f"total_steps={total_steps} teacher_words={teacher_words}")

    metrics_path = run_dir / "metrics.csv"
    new_metrics = not metrics_path.exists()
    mf = open(metrics_path, "a", newline="")
    mw = csv.writer(mf)
    if new_metrics:
        mw.writerow(["global_step", "epoch", "words_seen", "tokens_seen", "lr", "loss", "ce", "kl",
                     "grad_norm", "tokens_per_s", "wall_time_s"])

    # precision: "tf32" = fp32 weights/activations with TF32 tensor-core matmuls (NVIDIA Ampere+)
    if dev.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = cfg["amp"] == "tf32"
        torch.backends.cudnn.allow_tf32 = cfg["amp"] == "tf32"
    amp_dtype = {"none": None, "tf32": None, "fp16": torch.float16, "bf16": torch.bfloat16}[cfg["amp"]]
    scaler = torch.amp.GradScaler(dev.type) if amp_dtype == torch.float16 else None

    def meta_now(final=False):
        return {"run_name": cfg["run_name"], "role": cfg["role"], "condition": cfg["condition"],
                "tokenizer": tok_kind, "seed": cfg["seed"], "words_seen": st["words_seen"],
                "tokens_seen": st["tokens_seen"], "global_step": st["global_step"],
                "epoch": st["epoch"], "final": final, "params": params,
                "git_commit": git_commit()}

    def save_state():
        atomic_torch_save({"model": model.state_dict(), "optimizer": opt.state_dict(),
                           "progress": dict(st), "rng": rng_state()}, latest)

    model.train()
    B, MB = cfg["batch_size"], cfg["micro_batch"]
    n_micro = B // MB
    t_last_state = time.time()
    t_window, tok_window = time.time(), 0
    run_t0 = time.time() - st["wall_time"]
    bench_times = []

    while st["epoch"] < cfg["n_epochs"]:
        blocks, bwords = stream.blocks(st["epoch"])
        n_steps = steps_per_epoch[st["epoch"]]
        while st["step_in_epoch"] < n_steps:
            i = st["step_in_epoch"]
            batch = torch.from_numpy(blocks[i * B:(i + 1) * B]).to(dev)
            step_words = int(bwords[i * B:(i + 1) * B].sum())
            lr = lr_at(st["words_seen"], total_words, cfg["lr"], cfg["warmup_words"], cfg["min_lr_ratio"])
            for g in opt.param_groups:
                g["lr"] = lr

            t_step = time.time()
            opt.zero_grad(set_to_none=True)
            tot_l = tot_ce = tot_kl = 0.0
            for m in range(n_micro):
                x = batch[m * MB:(m + 1) * MB]
                with torch.autocast(dev.type, dtype=amp_dtype, enabled=amp_dtype is not None):
                    logits = model(input_ids=x).logits
                    if teacher is not None:
                        with torch.no_grad():
                            t_logits = teacher(input_ids=x).logits
                if teacher is not None:
                    loss, ce, kl = distill_loss(logits, t_logits, x, cfg["alpha"], cfg["temperature"])
                    tot_kl += kl.item() / n_micro
                else:
                    loss = ce = ce_loss(logits, x)
                loss = loss / n_micro
                (scaler.scale(loss) if scaler else loss).backward()
                tot_l += loss.item()
                tot_ce += ce.item() / n_micro
            if scaler:
                scaler.unscale_(opt)
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"]).item()
            if scaler:
                scaler.step(opt)
                scaler.update()
            else:
                opt.step()
            if not math.isfinite(tot_l):
                raise FloatingPointError(f"non-finite loss at step {st['global_step']}")

            st["step_in_epoch"] += 1
            st["global_step"] += 1
            st["words_seen"] += step_words
            st["tokens_seen"] += B * SEQ_LEN
            tok_window += B * SEQ_LEN

            if bench_steps:
                sync(dev)
                bench_times.append(time.time() - t_step)
                if len(bench_times) >= bench_steps:
                    steady = bench_times[5:] if len(bench_times) > 10 else bench_times
                    sec = float(np.mean(steady))
                    res = {"run": cfg["run_name"], "seconds_per_step": sec,
                           "tokens_per_s": B * SEQ_LEN / sec, "words_per_s": step_words / sec,
                           "total_steps": total_steps, "total_words": total_words,
                           "projected_hours": total_steps * sec / 3600, "params": params,
                           "amp": cfg["amp"], "micro_batch": MB,
                           "peak_mem_gb": peak_mem_gb(dev), "device": str(dev),
                           "last_loss": tot_l}
                    log.info("BENCH " + json.dumps(res))
                    mf.close()
                    return res
                continue

            if st["global_step"] % cfg["log_every"] == 0:
                now = time.time()
                tps = tok_window / max(now - t_window, 1e-9)
                t_window, tok_window = now, 0
                st["wall_time"] = now - run_t0
                mw.writerow([st["global_step"], st["epoch"], st["words_seen"], st["tokens_seen"],
                             f"{lr:.3e}", f"{tot_l:.4f}", f"{tot_ce:.4f}", f"{tot_kl:.4f}",
                             f"{gnorm:.3f}", f"{tps:.0f}", f"{st['wall_time']:.0f}"])
                mf.flush()
                eta_h = (total_words - st["words_seen"]) / max(st["words_seen"], 1) * st["wall_time"] / 3600
                log.info(f"step {st['global_step']}/{total_steps} ep {st['epoch']} words {st['words_seen']:,} "
                         f"lr {lr:.2e} loss {tot_l:.4f} ce {tot_ce:.4f} kl {tot_kl:.4f} gn {gnorm:.2f} "
                         f"tok/s {tps:.0f} eta {eta_h:.2f}h")

            # checkpoints by words seen
            for cw in CHECKPOINT_WORDS:
                name = ckpt_name(cw)
                if cw < total_words and st["words_seen"] >= cw and name not in st["saved"]:
                    if cfg["save_checkpoints"]:
                        save_checkpoint(model, hf_tok, run_dir / name, meta_now(), cfg["intermediate_dtype"])
                    st["saved"].append(name)
                    st["wall_time"] = time.time() - run_t0
                    save_state()
                    t_last_state = time.time()
                    log.info(f"CHECKPOINT {name} at words {st['words_seen']:,}")

            # early stop (smoke tests / LR sanity check only; the LR schedule is still the full-run one)
            if cfg.get("stop_at_words") and st["words_seen"] >= cfg["stop_at_words"]:
                st["wall_time"] = time.time() - run_t0
                save_state()
                save_checkpoint(model, hf_tok, run_dir / "stop", meta_now(), "float32")
                log.info(f"STOP at words {st['words_seen']:,} (stop_at_words={cfg['stop_at_words']:,})")
                mf.close()
                return {**meta_now(), "stopped": True, "last_loss": tot_l}

            if time.time() - t_last_state > cfg["state_every_min"] * 60:
                st["wall_time"] = time.time() - run_t0
                save_state()
                t_last_state = time.time()
        st["epoch"] += 1
        st["step_in_epoch"] = 0
        st["wall_time"] = time.time() - run_t0
        save_state()
        log.info(f"EPOCH {st['epoch']} done, words {st['words_seen']:,}")

    # final checkpoint: fp32, folder "final", plus chck_50M symlink for the eval pipeline
    st["wall_time"] = time.time() - run_t0
    final_meta = meta_now(final=True)
    final_meta["wall_time_s"] = st["wall_time"]
    final_meta["words_planned"] = total_words
    assert st["words_seen"] == total_words, (st["words_seen"], total_words)
    save_checkpoint(model, hf_tok, run_dir / "final", final_meta, "float32")
    link = run_dir / FINAL_ALIAS
    if not link.exists():
        try:
            link.symlink_to("final", target_is_directory=True)
        except OSError:
            pass  # Windows without symlink rights: common.resolve_ckpt maps chck_50M -> final
    save_state()
    (run_dir / "DONE").write_text(json.dumps(final_meta, indent=2))
    log.info(f"DONE {cfg['run_name']} words {st['words_seen']:,} wall {st['wall_time']/3600:.2f}h")
    mf.close()
    return final_meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=False)
    ap.add_argument("--run_name")
    ap.add_argument("--bench_steps", type=int, default=0)
    ap.add_argument("--micro_batch", type=int)
    ap.add_argument("--amp")
    ap.add_argument("--lr", type=float)
    ap.add_argument("--tokenizer")
    ap.add_argument("--role")
    ap.add_argument("--condition")
    ap.add_argument("--teacher_path")
    ap.add_argument("--n_epochs", type=int)
    ap.add_argument("--stop_at_words", type=int)
    ap.add_argument("--log_every", type=int)
    ap.add_argument("--seed", type=int)
    a = ap.parse_args()
    over = {k: v for k, v in vars(a).items() if k not in ("config", "bench_steps")}
    cfg = load_cfg(a.config, over)
    res = train(cfg, bench_steps=a.bench_steps)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
