"""Train the BPE and Unigram tokenizers (Hugging Face `tokenizers`).

Owner to review: Xiuwen (tokenizers).

Both tokenizers share *everything* except the model type (BPE vs Unigram) and its trainer:
- normalizer, pre-tokenizer, post-processor, decoder and special tokens are copied from the official
  BabyLM 2026 GPT-2 baseline (babylm-org/babylm-baselines, strict-gpt2/train_tokenizer.py):
    normalizer   : Prepend(" ") -> NFKC -> "\n" -> "\n " -> " *\n" -> "\n"
    pre-tokenizer: Split(<letter/number/punctuation regex>, isolated)
                   -> ByteLevel(add_prefix_space=False, use_regex=False)
                   -> Split(".{1,24}", isolated)     # pieces are at most 24 byte-chars
    post-process : <s> $A </s>
    decoder      : ByteLevel -> Strip(1 leading space) -> Replace("\n ", "\n")
    specials     : <unk> <s> </s> <pad> <mask> (ids 0-4)
- both trainers get the full 256-symbol byte alphabet (`initial_alphabet`), so no input can ever map
  to <unk>.
- vocab size 16,384 including the 5 special tokens.
- trained on the training split only, one document per training sequence.
"""
from __future__ import annotations

import json
from pathlib import Path

from tokenizers import Regex, Tokenizer, decoders, normalizers, pre_tokenizers, processors
from tokenizers.models import BPE, Unigram
from tokenizers.trainers import BpeTrainer, UnigramTrainer

from .common import SPECIAL_TOKENS, TOK_DIR, VOCAB_SIZE

SPLIT_REGEX = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|"
               r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
               r"\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def shared_components():
    """Normalizer / pre-tokenizer / decoder shared by both tokenizers."""
    normalizer = normalizers.Sequence([
        normalizers.Prepend(" "),
        normalizers.NFKC(),
        normalizers.Replace(Regex(r"\n"), "\n "),
        normalizers.Replace(Regex(r" *\n"), "\n"),
    ])
    pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(SPLIT_REGEX), behavior="isolated"),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=True, use_regex=False),
        pre_tokenizers.Split(Regex(r".{1,24}"), behavior="isolated"),
    ])
    decoder = decoders.Sequence([
        decoders.ByteLevel(),
        decoders.Strip(" ", left=1, right=0),
        decoders.Replace("\n ", "\n"),
    ])
    return normalizer, pre_tokenizer, decoder


def build_untrained(kind: str):
    """Return (tokenizer, trainer) for kind in {"bpe", "unigram"}."""
    alphabet = pre_tokenizers.ByteLevel.alphabet()
    if kind == "bpe":
        tok = Tokenizer(BPE(unk_token="<unk>"))
        trainer = BpeTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS,
                             initial_alphabet=alphabet, show_progress=False)
    elif kind == "unigram":
        tok = Tokenizer(Unigram())
        # HF UnigramTrainer (Kudo 2018): seeds a large candidate vocabulary of frequent substrings
        # (suffix-array based, pieces up to max_piece_length=16 chars) of the pre-tokenized words,
        # then alternates EM over segmentations with pruning of the pieces whose removal costs the
        # least likelihood (keeping shrinking_factor=0.75 per round) until vocab_size is reached.
        # Single characters of the alphabet are always kept.
        trainer = UnigramTrainer(vocab_size=VOCAB_SIZE, special_tokens=SPECIAL_TOKENS,
                                 unk_token="<unk>", initial_alphabet=alphabet,
                                 shrinking_factor=0.75, max_piece_length=16, n_sub_iterations=2,
                                 show_progress=False)
    else:
        raise ValueError(kind)
    normalizer, pre_tokenizer, decoder = shared_components()
    tok.normalizer = normalizer
    tok.pre_tokenizer = pre_tokenizer
    tok.decoder = decoder
    return tok, trainer


def finalize(tok: Tokenizer) -> Tokenizer:
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A </s>",
        pair="<s> $A </s> <s> $B </s>",
        special_tokens=[("<s>", tok.token_to_id("<s>")), ("</s>", tok.token_to_id("</s>"))],
    )
    return tok


def train_tokenizer(kind: str, texts, out_root: Path = TOK_DIR) -> Path:
    from transformers import PreTrainedTokenizerFast

    tok, trainer = build_untrained(kind)
    tok.train_from_iterator(texts, trainer=trainer)
    tok = finalize(tok)
    out_dir = out_root / kind
    out_dir.mkdir(parents=True, exist_ok=True)
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, bos_token="<s>", eos_token="</s>",
                                 unk_token="<unk>", pad_token="<pad>", mask_token="<mask>",
                                 model_max_length=512)
    hf.save_pretrained(out_dir)
    return out_dir


def load_raw(kind: str, root: Path = TOK_DIR) -> Tokenizer:
    return Tokenizer.from_file(str(root / kind / "tokenizer.json"))


def load_hf(kind: str, root: Path = TOK_DIR):
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(root / kind)


def component_json(tok: Tokenizer) -> dict:
    d = json.loads(tok.to_str())
    return {k: d[k] for k in ["normalizer", "pre_tokenizer", "post_processor", "decoder", "added_tokens"]}


if __name__ == "__main__":
    from .data import load_split
    train = load_split("train")
    texts = [d["text"] for d in train]
    for kind in ["bpe", "unigram"]:
        p = train_tokenizer(kind, texts)
        t = load_raw(kind)
        print(kind, "->", p, "vocab", t.get_vocab_size())
