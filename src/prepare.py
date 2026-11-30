"""Encode train/val splits with both tokenizers and write tokenizer statistics.

Owners to review: Vanessa (data), Xiuwen (tokenizer stats).

Outputs
- data/processed/{train,val}_{bpe,unigram}.npz  (tokens, words-per-token, doc offsets)
- results/tokenizer_stats.json / .md         (fertility, vocab overlap, example segmentations)
"""
from __future__ import annotations

import json

from .common import PROC_DIR, RESULTS_DIR
from .data import encode_split, load_split
from .tokenizer_train import load_raw

EXAMPLE_WORDS = [
    # morphologically complex words (+ a few frequent child-directed words)
    "unhappiness", "unbelievable", "teachers", "walked", "walking", "nationalization",
    "rethinking", "carefully", "children's", "doggies", "butterflies", "uncomfortable",
    "misunderstanding", "happily", "played", "goes", "went", "mommy", "kitty", "antidisestablishmentarianism",
]
EXAMPLE_SENTENCES = [
    "The keys to the cabinet are on the table.",
    "Mommy, can I have more tapioca please?",
    "She was unhappily rethinking her unbelievable mistakes.",
]


def main():
    stats = {}
    train, val = load_split("train"), load_split("val")
    vocabs = {}
    for kind in ["bpe", "unigram"]:
        tok = load_raw(kind)
        vocabs[kind] = set(tok.get_vocab().keys())
        s_tr = encode_split(tok, train, PROC_DIR / f"train_{kind}.npz")
        s_va = encode_split(tok, val, PROC_DIR / f"val_{kind}.npz")
        segs = {}
        for w in EXAMPLE_WORDS:
            e = tok.encode(" " + w, add_special_tokens=False)
            segs[w] = [tok.decode([i]) for i in e.ids]
        sents = {s: [tok.decode([i]) for i in tok.encode(s, add_special_tokens=False).ids] for s in EXAMPLE_SENTENCES}
        stats[kind] = {"vocab_size": tok.get_vocab_size(), "train": s_tr, "val": s_va,
                       "segmentations": segs, "sentences": sents}
        print(kind, s_tr, s_va)
    inter = len(vocabs["bpe"] & vocabs["unigram"])
    stats["vocab_overlap"] = {"shared_types": inter, "jaccard": inter / len(vocabs["bpe"] | vocabs["unigram"])}
    RESULTS_DIR.mkdir(exist_ok=True)
    (RESULTS_DIR / "tokenizer_stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False), encoding="utf-8")

    lines = ["# Tokenizer statistics", "",
             "| tokenizer | vocab | train tokens | train words | fertility (tok/word) train | val tokens | val words | fertility val |",
             "|---|---|---|---|---|---|---|---|"]
    for k in ["bpe", "unigram"]:
        s = stats[k]
        lines.append(f"| {k} | {s['vocab_size']} | {s['train']['n_tokens']:,} | {s['train']['n_words']:,} | "
                     f"{s['train']['fertility_tokens_per_word']:.4f} | {s['val']['n_tokens']:,} | {s['val']['n_words']:,} | "
                     f"{s['val']['fertility_tokens_per_word']:.4f} |")
    lines += ["", f"Shared vocabulary entries: {inter} (Jaccard {stats['vocab_overlap']['jaccard']:.3f})", "",
              "## Example segmentations (word preceded by a space; `|` = token boundary)", "",
              "| word | BPE | Unigram |", "|---|---|---|"]
    for w in EXAMPLE_WORDS:
        b = "\\|".join(stats["bpe"]["segmentations"][w]).replace(" ", "␣")
        u = "\\|".join(stats["unigram"]["segmentations"][w]).replace(" ", "␣")
        lines.append(f"| {w} | {b} | {u} |")
    lines += ["", "## Example sentences", ""]
    for s in EXAMPLE_SENTENCES:
        lines.append(f"- `{s}`")
        for k in ["bpe", "unigram"]:
            lines.append(f"  - {k}: `{'|'.join(stats[k]['sentences'][s])}`")
    (RESULTS_DIR / "tokenizer_stats.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
