"""GPT-2 model construction for teachers and students.

Owners to review: Lukas (student), Raymond (teacher).

Both are `GPT2LMHeadModel` with tied input/output embeddings, context length 512, GELU (gelu_new),
dropout 0.1 and the standard GPT-2 init (normal(0, 0.02), scaled residual projections), following
the official BabyLM 2026 GPT-2 baseline config except for size and context length.
"""
from __future__ import annotations

import torch
from transformers import GPT2Config, GPT2LMHeadModel

from .common import SEQ_LEN, VOCAB_SIZE

SIZES = {
    "teacher": dict(n_layer=12, n_embd=768, n_head=12, n_inner=3072),
    "student": dict(n_layer=6, n_embd=512, n_head=8, n_inner=2048),
    "tiny": dict(n_layer=2, n_embd=64, n_head=2, n_inner=256),  # tests only
}


def make_config(size: str, bos_id: int, eos_id: int, pad_id: int | None = None,
                vocab_size: int = VOCAB_SIZE, dropout: float = 0.1) -> GPT2Config:
    s = SIZES[size]
    return GPT2Config(
        vocab_size=vocab_size,
        n_positions=SEQ_LEN,
        n_ctx=SEQ_LEN,
        n_layer=s["n_layer"], n_embd=s["n_embd"], n_head=s["n_head"], n_inner=s["n_inner"],
        activation_function="gelu_new",
        resid_pdrop=dropout, embd_pdrop=dropout, attn_pdrop=dropout,
        layer_norm_epsilon=1e-5,
        initializer_range=0.02,
        bos_token_id=bos_id, eos_token_id=eos_id, pad_token_id=pad_id,
        tie_word_embeddings=True,
        use_cache=False,
    )


def build_model(size: str, bos_id: int, eos_id: int, pad_id: int | None = None, seed: int = 0,
                vocab_size: int = VOCAB_SIZE, dropout: float = 0.1) -> GPT2LMHeadModel:
    """Build a freshly initialised model. `seed` controls the initialisation."""
    cfg = make_config(size, bos_id, eos_id, pad_id, vocab_size, dropout)
    torch.manual_seed(seed)
    model = GPT2LMHeadModel(cfg)
    assert model.transformer.wte.weight is model.lm_head.weight, "embeddings must be tied"
    return model


def count_params(model: torch.nn.Module) -> dict:
    """Unique parameters (tied embedding counted once), plus the non-embedding count."""
    seen, total = set(), 0
    for p in model.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    emb = model.transformer.wte.weight.numel() + model.transformer.wpe.weight.numel()
    return {"total": total, "non_embedding": total - emb}
