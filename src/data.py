"""Data preparation: documents, train/validation split, tokenization caches and epoch streams.

Owner to review: Vanessa (data).

Pipeline
1. `build_documents()` reads the six raw BabyLM 2026 Strict-Small files and cuts them into documents.
   Simple Wiki has explicit article headers ("= = = Title = = ="), so each article is one document.
   The other files have no document markers, so they are cut into consecutive-line pseudo-documents
   of >= DOC_TARGET_WORDS whitespace words (never splitting a line).
2. `split_documents()` holds out ~2% of documents (fixed SPLIT_SEED). Tokenizers and models only
   ever see the training split.
3. `encode_split()` tokenizes each document and records, for every token, how many whitespace words
   *start* inside that token ("words-per-token", wpt). Summing wpt over any token span gives the
   exact number of whitespace words in it, which is how budgets, LR schedules and checkpoints are
   measured in words rather than tokens.
4. `EpochStream` builds the training token stream for an epoch: documents in a permuted order
   (seed DATA_ORDER_SEED + epoch, identical for every run), each wrapped as <s> doc </s>,
   concatenated, cut into SEQ_LEN blocks (remainder dropped), and the block order shuffled with the
   same seed. Every run with the same tokenizer sees exactly the same batches.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .common import (DOC_TARGET_WORDS, PROC_DIR, RAW_DIR, SEQ_LEN, SOURCE_FILES, SPLIT_SEED,
                     VAL_FRACTION, DATA_ORDER_SEED, count_words)

WIKI_HEADER = re.compile(r"^= = = .* = = =\s*$")
_WORD_START = re.compile(r"\S+")


# ----------------------------------------------------------------------------- documents
def _chunk_lines(lines: list[str], target_words: int) -> list[str]:
    """Group consecutive lines into pseudo-documents of >= target_words words."""
    docs, cur, cur_words = [], [], 0
    for line in lines:
        cur.append(line)
        cur_words += count_words(line)
        if cur_words >= target_words:
            docs.append("\n".join(cur))
            cur, cur_words = [], 0
    if cur:
        docs.append("\n".join(cur))
    return docs


def _wiki_articles(lines: list[str]) -> list[str]:
    docs, cur = [], []
    for line in lines:
        if WIKI_HEADER.match(line) and cur:
            docs.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        docs.append("\n".join(cur))
    return docs


def build_documents(raw_dir: Path = RAW_DIR) -> list[dict]:
    """Return a list of {doc_id, source, text, n_words} in corpus order."""
    out = []
    for fname in SOURCE_FILES:
        source = fname.replace(".train.txt", "")
        lines = (raw_dir / fname).read_text(encoding="utf-8").split("\n")
        if lines and lines[-1] == "":
            lines = lines[:-1]
        docs = _wiki_articles(lines) if source == "simple_wiki" else _chunk_lines(lines, DOC_TARGET_WORDS)
        for i, text in enumerate(docs):
            out.append({"doc_id": f"{source}-{i:06d}", "source": source, "text": text,
                        "n_words": count_words(text)})
    return out


def split_documents(docs: list[dict], val_fraction: float = VAL_FRACTION, seed: int = SPLIT_SEED):
    """Deterministic document-level split. Returns (train_docs, val_docs) in corpus order."""
    rng = np.random.default_rng(seed)
    n_val = int(round(val_fraction * len(docs)))
    val_idx = set(rng.choice(len(docs), size=n_val, replace=False).tolist())
    train = [d for i, d in enumerate(docs) if i not in val_idx]
    val = [d for i, d in enumerate(docs) if i in val_idx]
    return train, val


def write_splits(out_dir: Path = PROC_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    docs = build_documents()
    train, val = split_documents(docs)
    for name, split in [("train", train), ("val", val)]:
        with open(out_dir / f"{name}.jsonl", "w", encoding="utf-8") as f:
            for d in split:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")
    stats = {
        "n_docs_total": len(docs),
        "n_docs_train": len(train), "n_docs_val": len(val),
        "words_total": sum(d["n_words"] for d in docs),
        "words_train": sum(d["n_words"] for d in train),
        "words_val": sum(d["n_words"] for d in val),
        "per_source": {},
    }
    for src in sorted({d["source"] for d in docs}):
        stats["per_source"][src] = {
            "docs_train": sum(1 for d in train if d["source"] == src),
            "docs_val": sum(1 for d in val if d["source"] == src),
            "words_train": sum(d["n_words"] for d in train if d["source"] == src),
            "words_val": sum(d["n_words"] for d in val if d["source"] == src),
        }
    (out_dir / "split_stats.json").write_text(json.dumps(stats, indent=2))
    return stats


def load_split(name: str, proc_dir: Path = PROC_DIR) -> list[dict]:
    with open(proc_dir / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


# ----------------------------------------------------------------------------- word attribution
def words_per_token(text: str, offsets: list[tuple[int, int]]) -> np.ndarray:
    """For each token, the number of whitespace words whose first character falls in that token.

    A word start at char p is assigned to the first token whose end offset is > p. With byte-level
    tokenizers a multi-byte character can be split across several tokens that share offsets; the
    first of them gets the word. The result always sums to count_words(text).
    """
    n_tok = len(offsets)
    starts = np.fromiter((m.start() for m in _WORD_START.finditer(text)), dtype=np.int64)
    if n_tok == 0:
        assert len(starts) == 0
        return np.zeros(0, dtype=np.uint8)
    ends = np.array([e for _, e in offsets], dtype=np.int64)
    # offsets are non-decreasing; make ends monotone to be safe
    ends = np.maximum.accumulate(ends)
    idx = np.searchsorted(ends, starts, side="right")
    idx = np.minimum(idx, n_tok - 1)
    wpt = np.bincount(idx, minlength=n_tok)
    assert wpt.sum() == len(starts)
    assert wpt.max(initial=0) < 256
    return wpt.astype(np.uint8)


# ----------------------------------------------------------------------------- encoding caches
def encode_split(tokenizer, docs: list[dict], out_path: Path) -> dict:
    """Tokenize docs (no special tokens) and save tokens, words-per-token and doc offsets (npz).

    `tokenizer` is a `tokenizers.Tokenizer` (fast, raw). Returns summary stats.
    """
    texts = [d["text"] for d in docs]
    encs = tokenizer.encode_batch(texts, add_special_tokens=False)
    toks, wpts, lens = [], [], []
    for text, enc in zip(texts, encs):
        ids = np.asarray(enc.ids, dtype=np.uint16)
        w = words_per_token(text, enc.offsets)
        toks.append(ids)
        wpts.append(w)
        lens.append(len(ids))
    tokens = np.concatenate(toks)
    wpt = np.concatenate(wpts)
    doc_offsets = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, tokens=tokens, wpt=wpt, doc_offsets=doc_offsets,
             doc_words=np.array([d["n_words"] for d in docs], dtype=np.int64))
    n_words = int(wpt.sum())
    assert n_words == sum(d["n_words"] for d in docs), "word attribution lost words"
    return {"n_docs": len(docs), "n_tokens": int(len(tokens)), "n_words": n_words,
            "fertility_tokens_per_word": len(tokens) / max(n_words, 1)}


@dataclass
class EncodedSplit:
    tokens: np.ndarray
    wpt: np.ndarray
    doc_offsets: np.ndarray
    doc_words: np.ndarray

    @classmethod
    def load(cls, path: Path) -> "EncodedSplit":
        z = np.load(path)
        return cls(z["tokens"], z["wpt"], z["doc_offsets"], z["doc_words"])

    @property
    def n_docs(self) -> int:
        return len(self.doc_offsets) - 1

    def doc(self, i: int):
        a, b = self.doc_offsets[i], self.doc_offsets[i + 1]
        return self.tokens[a:b], self.wpt[a:b]


class EpochStream:
    """Deterministic per-epoch block stream (see module docstring).

    blocks(epoch) -> (tokens[n_blocks, SEQ_LEN] int64, words[n_blocks] int64)
    """

    def __init__(self, enc: EncodedSplit, bos_id: int, eos_id: int, seq_len: int = SEQ_LEN,
                 data_seed: int = DATA_ORDER_SEED):
        self.enc, self.bos, self.eos, self.seq_len, self.seed = enc, bos_id, eos_id, seq_len, data_seed
        self._cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def doc_order(self, epoch: int) -> np.ndarray:
        return np.random.default_rng(self.seed + epoch).permutation(self.enc.n_docs)

    def blocks(self, epoch: int):
        if epoch in self._cache:
            return self._cache[epoch]
        order = self.doc_order(epoch)
        rng = np.random.default_rng(self.seed + epoch)
        rng.permutation(self.enc.n_docs)  # advance identically to doc_order
        tok_parts, w_parts = [], []
        for i in order:
            t, w = self.enc.doc(i)
            tok_parts += [np.array([self.bos], dtype=np.uint16), t, np.array([self.eos], dtype=np.uint16)]
            w_parts += [np.zeros(1, np.uint8), w, np.zeros(1, np.uint8)]
        stream = np.concatenate(tok_parts).astype(np.int64)
        wstream = np.concatenate(w_parts).astype(np.int64)
        n_blocks = len(stream) // self.seq_len
        stream = stream[: n_blocks * self.seq_len].reshape(n_blocks, self.seq_len)
        words = wstream[: n_blocks * self.seq_len].reshape(n_blocks, self.seq_len).sum(1)
        perm = rng.permutation(n_blocks)
        out = (stream[perm], words[perm])
        self._cache = {epoch: out}  # keep only one epoch in memory
        return out

    def words_per_epoch(self, epoch: int) -> int:
        return int(self.blocks(epoch)[1].sum())


if __name__ == "__main__":
    print(json.dumps(write_splits(), indent=2))
