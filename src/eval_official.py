"""Thin wrapper that runs the official BabyLM 2026 evaluation pipeline on our local checkpoints.

Owner to review: Kyle (evaluation).

The official pipeline (external/babylm-eval/strict, commit pinned in METHODS_FACTS.md) addresses
intermediate checkpoints as Hugging Face *revisions* (branches named chck_1M ... chck_100M). Our
checkpoints live in local folders run_dir/chck_1M/, run_dir/chck_2M/, ... . Hugging Face ignores
`revision=` for local paths, so this wrapper patches the `from_pretrained` entry points used by the
pipeline to map (local_dir, revision) -> local_dir/revision. It also forces model weights to load
as float32 (intermediate checkpoints are stored in fp16) and moves evaluation to Apple MPS (the
pipeline only knows cuda/cpu). No scoring code from the pipeline is modified.

CLI:
    python -m src.eval_official fast  --run runs/a_bpe_hard_s0 --revision chck_1M
    python -m src.eval_official fast_all --run runs/a_bpe_hard_s0
    python -m src.eval_official full  --run runs/a_bpe_hard_s0          # final model (chck_50M)
    python -m src.eval_official aoa   --run runs/a_bpe_hard_s0
"""
from __future__ import annotations

import argparse
import contextlib
import json
import os
import sys
import time
from pathlib import Path

import torch

from .common import CHECKPOINT_WORDS, EVAL_REPO, RESULTS_DIR, best_device, ckpt_name, resolve_ckpt

if str(EVAL_REPO) not in sys.path:
    sys.path.insert(0, str(EVAL_REPO))

EVAL_OUT = RESULTS_DIR / "official"
FAST = EVAL_REPO / "evaluation_data" / "fast_eval"
FULL = EVAL_REPO / "evaluation_data" / "full_eval"


def _dev() -> torch.device:
    """CUDA > MPS > CPU; EVAL_DEVICE (e.g. cpu) overrides (used to run evals alongside GPU training)."""
    return best_device(os.environ.get("EVAL_DEVICE"))


def _fix(path, kwargs, is_model: bool):
    rev = kwargs.get("revision")
    p = Path(str(path))
    if p.is_dir() and rev is not None:
        sub = resolve_ckpt(p, rev)
        if sub is not None:
            path = str(sub)
        elif rev != "main":
            raise FileNotFoundError(f"no local checkpoint {p / rev}")
        kwargs = {k: v for k, v in kwargs.items() if k != "revision"}
    if is_model:
        kwargs.pop("torch_dtype", None)
        kwargs["dtype"] = torch.float32
    return path, kwargs


@contextlib.contextmanager
def resolve_revision_patch():
    import transformers
    from transformers import (AutoModelForCausalLM, AutoProcessor, AutoTokenizer,
                              PreTrainedTokenizerFast)
    targets = [(AutoModelForCausalLM, True), (AutoTokenizer, False), (AutoProcessor, False),
               (PreTrainedTokenizerFast, False), (transformers.GPT2LMHeadModel, True)]
    saved = []
    for cls, is_model in targets:
        own = cls.__dict__.get("from_pretrained")  # None if inherited
        func = getattr(cls, "from_pretrained").__func__

        def make(func=func, is_model=is_model):
            def patched(klass, path, *args, **kwargs):
                path, kwargs = _fix(path, kwargs, is_model)
                return func(klass, path, *args, **kwargs)
            return classmethod(patched)

        setattr(cls, "from_pretrained", make())
        saved.append((cls, own))
    try:
        yield
    finally:
        for cls, own in reversed(saved):
            if own is None:
                delattr(cls, "from_pretrained")
            else:
                setattr(cls, "from_pretrained", own)


def _set_pipeline_device():
    import evaluation_pipeline.sentence_zero_shot.compute_results as cr
    import evaluation_pipeline.sentence_zero_shot.run as zr
    import evaluation_pipeline.reading.run as rr
    for m in (cr, zr, rr):
        m.DEVICE = _dev()


def run_zero_shot(run_dir: Path, revision: str, task: str, data_path: Path, batch_size: int = 64):
    """Calls evaluation_pipeline.sentence_zero_shot.run.main() with the official arguments."""
    import evaluation_pipeline.sentence_zero_shot.run as zr
    _set_pipeline_device()
    argv = ["run", "--model_path_or_name", str(run_dir), "--backend", "causal", "--task", task,
            "--data_path", str(data_path), "--save_predictions", "--revision_name", revision,
            "--output_dir", str(EVAL_OUT), "--batch_size", str(batch_size)]
    old = sys.argv
    sys.argv = argv
    try:
        with resolve_revision_patch():
            zr.main()
    finally:
        sys.argv = old


def run_reading(run_dir: Path, revision: str, data_path: Path):
    """The official reading/run.py has no main(): its code is under `if __name__ == "__main__"`, so run
    the module as a script. Its module-level DEVICE picks CUDA when available."""
    import runpy
    argv = ["run", "--model_path_or_name", str(run_dir), "--backend", "causal", "--data_path", str(data_path),
            "--revision_name", revision, "--output_dir", str(EVAL_OUT)]
    old = sys.argv
    sys.argv = argv
    try:
        with resolve_revision_patch():
            runpy.run_module("evaluation_pipeline.reading.run", run_name="__main__", alter_sys=True)
    finally:
        sys.argv = old


def _task_done(run_dir: Path, revision: str, sub: str) -> bool:
    """True if the official output for this task already exists (lets full_extra resume per task)."""
    d = EVAL_OUT / run_dir.name / revision / "zero_shot" / "causal" / sub
    return (d / "best_temperature_report.txt").exists() or (d / "report.txt").exists()


def fast(run_dir: Path, revision: str):
    """Intermediate-checkpoint evaluation: BLiMP fast + BLiMP supplement fast."""
    run_zero_shot(run_dir, revision, "blimp", FAST / "blimp_fast")
    run_zero_shot(run_dir, revision, "blimp", FAST / "supplement_fast")


def full_blimp(run_dir: Path, revision: str = "chck_50M"):
    """Final-model BLiMP + supplement (full filtered sets): the critical-path part of the suite."""
    run_zero_shot(run_dir, revision, "blimp", FULL / "blimp_filtered")
    run_zero_shot(run_dir, revision, "blimp", FULL / "supplement_filtered")


def full_extra(run_dir: Path, revision: str = "chck_50M"):
    """Rest of the final-model zero-shot suite (slow; run in the backfill phase). Skips finished tasks.

    Entity tracking uses batch 8: at 64 its long items overflow 16 GB VRAM into shared system memory
    on Windows (~60 s/batch). Items are scored independently, so batch size changes speed, not scores."""
    if not _task_done(run_dir, revision, "entity_tracking/entity_tracking"):
        run_zero_shot(run_dir, revision, "entity_tracking", FULL / "entity_tracking", batch_size=8)
    if not _task_done(run_dir, revision, "comps/comps"):
        run_zero_shot(run_dir, revision, "comps", FULL / "comps")
    if not _task_done(run_dir, revision, "reading"):
        run_reading(run_dir, revision, FULL / "reading" / "reading_data.csv")


def full(run_dir: Path, revision: str = "chck_50M"):
    """Final-model zero-shot suite available without credentials (EWoK full is gated: see DECISIONS)."""
    full_blimp(run_dir, revision)
    full_extra(run_dir, revision)


def available_revisions(run_dir: Path) -> list[str]:
    out = []
    for w in CHECKPOINT_WORDS:
        d = resolve_ckpt(run_dir, ckpt_name(w))
        if d is not None and (d / "config.json").exists():
            out.append(ckpt_name(w))
    return out


def aoa(run_dir: Path, steps: list[str] | None = None):
    """Official AoA (Chang & Bergen 2022) over all checkpoints present for this run.

    Mirrors evaluation_pipeline/AoA_word/run.py:main(), except that (1) the device is MPS and
    (2) the checkpoint list is restricted to the checkpoints we have (1M..10M, 20M..50M; the
    official strict-small list runs to 100M because the official budget is 100M words).
    """
    from transformers import AutoTokenizer
    from evaluation_pipeline.AoA_word.eval_util import JsonProcessor, StepConfig, load_eval
    from evaluation_pipeline.AoA_word.evaluation_functions import StepSurprisalExtractor
    from evaluation_pipeline.utils import AoAEvaluator

    word_path = FULL / "aoa" / "cdi_childes.json"
    target_words, contexts = load_eval(word_path, 0, False)
    out_dir = EVAL_OUT / run_dir.name / "main" / "zero_shot" / "causal" / "AoA_word"
    out_dir.mkdir(parents=True, exist_ok=True)
    resume = out_dir / "resume" / "surprisal.json"
    resume.parent.mkdir(exist_ok=True)

    cfg = StepConfig(resume=False, track="strict-small")
    have = set(steps or available_revisions(run_dir))
    pairs = [(s, w) for s, w in zip(cfg.steps, cfg.word_counts) if s in have]
    # resume: skip steps already in the resume file
    done = set()
    if resume.exists():
        done = {r["step"] for r in JsonProcessor.load_json(resume).get("results", [])}
    pairs = [(s, w) for s, w in pairs if s not in done]
    cfg.steps, cfg.word_counts = [p[0] for p in pairs], [p[1] for p in pairs]

    with resolve_revision_patch():
        ex = StepSurprisalExtractor(config=cfg, model_name=str(run_dir), backend="causal", device=str(_dev()))
        data = ex.analyze_steps(contexts=contexts, target_words=target_words, resume_path=resume)
        data = JsonProcessor.load_json(resume) if resume.exists() else data
        JsonProcessor.save_json(data, out_dir / "surprisal.json")
        tok = AutoTokenizer.from_pretrained(str(run_dir), revision=sorted(have, key=lambda s: int(s[5:-1]))[-1])
        res = AoAEvaluator(FULL / "aoa" / "cdi_human.csv").compute_curve_fitness(data, tok)
    JsonProcessor.save_json({"aoa": res["curve_fitness"], "n_steps": len(have),
                             "steps": sorted(have, key=lambda s: int(s[5:-1]))}, out_dir / "aoa_score.json")
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["fast", "fast_all", "full", "full_blimp", "full_extra", "aoa"])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--revision", default=None)
    a = ap.parse_args()
    run = a.run.resolve()
    t0 = time.time()
    if a.mode == "fast":
        fast(run, a.revision)
    elif a.mode == "fast_all":
        for rev in available_revisions(run):
            marker = EVAL_OUT / run.name / rev / "zero_shot" / "causal" / "blimp" / "supplement_fast" / "best_temperature_report.txt"
            if marker.exists():
                continue
            fast(run, rev)
    elif a.mode == "full":
        full(run, a.revision or "chck_50M")
    elif a.mode == "full_blimp":
        full_blimp(run, a.revision or "chck_50M")
    elif a.mode == "full_extra":
        full_extra(run, a.revision or "chck_50M")
    elif a.mode == "aoa":
        aoa(run)
    print(json.dumps({"mode": a.mode, "run": str(run), "seconds": time.time() - t0}))


if __name__ == "__main__":
    main()
