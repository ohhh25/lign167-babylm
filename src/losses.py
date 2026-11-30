"""Training losses: next-token cross-entropy and Hinton-style distillation.

Owner to review: Tracy (distillation).

    L = alpha * CE(student, gold) + (1 - alpha) * T^2 * KL( softmax(z_T / T) || softmax(z_S / T) )

KL is summed over the vocabulary and averaged over predicted token positions (same averaging as CE),
which is what Baby Llama and PyTorch's `kl_div(reduction="batchmean")` over flattened positions do.
All loss arithmetic is done in float32.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def shift(logits: torch.Tensor, input_ids: torch.Tensor):
    """Logits at position t predict token t+1."""
    return logits[:, :-1, :], input_ids[:, 1:]


def ce_loss(student_logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    lg, tgt = shift(student_logits, input_ids)
    return F.cross_entropy(lg.float().reshape(-1, lg.size(-1)), tgt.reshape(-1))


def kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float) -> torch.Tensor:
    """Mean over positions of KL(p_T || p_S) at temperature T (not yet multiplied by T^2)."""
    s = student_logits[:, :-1, :].float() / temperature
    t = teacher_logits[:, :-1, :].float() / temperature
    log_p_s = F.log_softmax(s, dim=-1).reshape(-1, s.size(-1))
    log_p_t = F.log_softmax(t, dim=-1).reshape(-1, t.size(-1))
    # sum_v p_T (log p_T - log p_S), averaged over positions
    return F.kl_div(log_p_s, log_p_t, reduction="batchmean", log_target=True)


def distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, input_ids: torch.Tensor,
                 alpha: float = 0.5, temperature: float = 2.0):
    """Returns (total, ce, kl). With alpha=1 total == ce exactly."""
    ce = ce_loss(student_logits, input_ids)
    kl = kl_loss(student_logits, teacher_logits, temperature)
    total = alpha * ce + (1.0 - alpha) * (temperature ** 2) * kl
    return total, ce, kl
