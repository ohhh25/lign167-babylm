"""Held-out bits per word and per-frequency-bin word surprisal (H-word analysis).

Owner to review: Kyle (evaluation).

Definitions
- Validation documents are scored as <s> + document tokens (no </s>), in windows of 512 tokens
  with stride 256: the first window scores every token, later windows score only their last 256
  tokens, so every token after the first is predicted with >= 256 tokens of context (or all
  preceding tokens if fewer).
- Token surprisal is -log2 p(token | context).
- **Bits per word** = sum of all token surprisals / number of whitespace words in the validation
  split. This is comparable across tokenizers (per-token perplexity is not).
- **Word surprisal** of a whitespace word = sum of the surprisals of its tokens. Token i belongs to
  the word whose first character lies in the span between the start of the token containing that
  word's first char and the token containing the next word's first char (see data.words_per_token).
  So "dog." = " dog" + "."; a newline token goes to the preceding word.
- **Frequency bins**: a word occurrence's type key is the lowercased word with leading/trailing
  non-alphanumeric characters stripped; types with an empty key (pure punctuation) are excluded from
  bins. Frequency = count of that key in the training split. Bins: 0 (unseen), 1-10, 11-100,
  101-1000, >1000.

CLI:
    python -m src.eval_surprisal --run runs/a_bpe_hard_s0 [--revision chck_1M | --all]
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from .common import CHECKPOINT_WORDS, PROC_DIR, RESULTS_DIR, SEQ_LEN, best_device, ckpt_name, resolve_ckpt
from .data import EncodedSplit, load_split

BINS = [("0", 0, 0), ("1-10", 1, 10), ("11-100", 11, 100), ("101-1k", 101, 1000), (">1k", 1001, 10**12)]
_STRIP = re.compile(r"^[^\w]+|[^\w]+$", flags=re.UNICODE)
OUT = RESULTS_DIR / "surprisal"


def type_key(word: str) -> str:
    return _STRIP.sub("", word.lower())


def bin_of(freq: int) -> str:
    for name, lo, hi in BINS:
        if lo <= freq <= hi:
            return name
    raise ValueError(freq)


def train_freqs() -> Counter:
    path = PROC_DIR / "train_type_freq.json"
    if path.exists():
        return Counter(json.loads(path.read_text()))
    c = Counter()
    for d in load_split("train"):
        c.update(k for k in (type_key(w) for w in d["text"].split()) if k)
    path.write_text(json.dumps(c))
    return c


def build_windows(doc_tokens: np.ndarray, bos: int, seq_len: int = SEQ_LEN, stride: int = SEQ_LEN // 2):
    """Return list of (input_ids, score_from) for a document; positions index into [bos]+tokens."""
    ids = np.concatenate([[bos], doc_tokens]).astype(np.int64)
    n = len(ids)
    out, prev_end = [], 1  # position 0 (<s>) is never a target
    for begin in range(0, n, stride):
        end = min(begin + seq_len, n)
        # (window ids, window start in [bos]+tokens, first window-relative position to score)
        out.append((ids[begin:end], begin, max(prev_end - begin, 1)))
        prev_end = end
        if end == n:
            break
    return out


@torch.no_grad()
def token_surprisals(model, doc_tokens: np.ndarray, bos: int, device, batch: int = 16) -> np.ndarray:
    """Surprisal (bits) for every document token, i.e. positions 1..n of [bos]+tokens."""
    wins = build_windows(doc_tokens, bos)
    n = len(doc_tokens) + 1
    out = np.full(n, np.nan, dtype=np.float64)
    for i in range(0, len(wins), batch):
        chunk = wins[i:i + batch]
        L = max(len(w[0]) for w in chunk)
        x = torch.zeros(len(chunk), L, dtype=torch.long)
        att = torch.zeros(len(chunk), L, dtype=torch.long)
        for j, (w, _, _) in enumerate(chunk):
            x[j, :len(w)] = torch.from_numpy(w)
            att[j, :len(w)] = 1
        logits = model(input_ids=x.to(device), attention_mask=att.to(device)).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1)
        tgt = x[:, 1:].to(device)
        s = (-lp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1) / np.log(2)).cpu().numpy()
        for j, (w, wstart, first) in enumerate(chunk):
            # target position p in window (p>=1) is predicted by logits at p-1
            for p in range(max(first, 1), len(w)):
                out[wstart + p] = s[j, p - 1]
    assert not np.isnan(out[1:]).any()
    return out[1:]


def evaluate_checkpoint(ckpt_dir: Path, tokenizer_kind: str, device=None, freqs: Counter | None = None) -> dict:
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import os
    device = device or best_device(os.environ.get("EVAL_DEVICE"))
    tok = AutoTokenizer.from_pretrained(ckpt_dir)
    model = AutoModelForCausalLM.from_pretrained(ckpt_dir, dtype=torch.float32).to(device).eval()
    enc = EncodedSplit.load(PROC_DIR / f"val_{tokenizer_kind}.npz")
    docs = load_split("val")
    freqs = freqs if freqs is not None else train_freqs()
    total_bits, total_words, n_tokens = 0.0, 0, 0
    bin_sum = {b[0]: 0.0 for b in BINS}
    bin_n = {b[0]: 0 for b in BINS}
    for i, d in enumerate(docs):
        t, wpt = enc.doc(i)
        s = token_surprisals(model, t, tok.bos_token_id, device)
        total_bits += float(s.sum())
        n_tokens += len(t)
        words = d["text"].split()
        assert int(wpt.sum()) == len(words)
        total_words += len(words)
        widx = np.cumsum(wpt.astype(np.int64)) - 1
        mask = widx >= 0
        wsurp = np.bincount(widx[mask], weights=s[mask], minlength=len(words))
        for w, ws in zip(words, wsurp):
            k = type_key(w)
            if not k:
                continue
            b = bin_of(freqs.get(k, 0))
            bin_sum[b] += ws
            bin_n[b] += 1
    meta = json.loads((ckpt_dir / "meta.json").read_text()) if (ckpt_dir / "meta.json").exists() else {}
    return {
        "checkpoint": ckpt_dir.name, "words_seen": meta.get("words_seen"),
        "bits_per_word": total_bits / total_words, "bits_per_token": total_bits / n_tokens,
        "total_bits": total_bits, "n_words": total_words, "n_tokens": n_tokens,
        "bin_mean_surprisal_bits": {b: (bin_sum[b] / bin_n[b] if bin_n[b] else None) for b in bin_sum},
        "bin_n_occurrences": bin_n,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--revision")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    run = a.run.resolve()
    cfg = json.loads((run / "config_resolved.json").read_text()) if (run / "config_resolved.json").exists() else {}
    kind = cfg.get("tokenizer") or json.loads((run / "final" / "meta.json").read_text())["tokenizer"]
    revs = [a.revision] if a.revision else [ckpt_name(w) for w in CHECKPOINT_WORDS
                                            if resolve_ckpt(run, ckpt_name(w)) is not None]
    freqs = train_freqs()
    out_dir = OUT / run.name
    out_dir.mkdir(parents=True, exist_ok=True)
    for r in revs:
        f = out_dir / f"{r}.json"
        if f.exists() and not a.revision:
            continue
        res = evaluate_checkpoint(resolve_ckpt(run, r), kind, freqs=freqs)
        res["checkpoint"] = r
        res["run"] = run.name
        f.write_text(json.dumps(res, indent=2))
        print(r, f"bpw={res['bits_per_word']:.4f}", res["bin_mean_surprisal_bits"])


if __name__ == "__main__":
    main()
