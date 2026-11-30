"""Pre-flight tests required by CLAUDE.md section 6 (run: pytest -q)."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
import torch

from src.common import CHECKPOINT_WORDS, PROC_DIR, TOK_DIR, VOCAB_SIZE, count_words
from src.data import EncodedSplit, EpochStream, _chunk_lines, _wiki_articles, words_per_token
from src.losses import ce_loss, distill_loss, kl_loss
from src.model import build_model, count_params

HAVE_TOK = (TOK_DIR / "bpe" / "tokenizer.json").exists() and (TOK_DIR / "unigram" / "tokenizer.json").exists()


# ----------------------------------------------------------------------------- word counting
def test_count_words_basic():
    assert count_words("hello world") == 2
    assert count_words("  hello\tworld\n\nfoo  ") == 3
    assert count_words("") == 0
    assert count_words("don't stop-me now!") == 3


def test_words_per_token_sums_and_positions():
    text = "ab cd\nef"
    # pretend tokens: "ab", " c", "d", "\n", "ef"
    offsets = [(0, 2), (2, 4), (4, 5), (5, 6), (6, 8)]
    w = words_per_token(text, offsets)
    assert w.tolist() == [1, 1, 0, 0, 1]
    assert w.sum() == count_words(text)


@pytest.mark.skipif(not HAVE_TOK, reason="tokenizers not trained yet")
@pytest.mark.parametrize("kind", ["bpe", "unigram"])
def test_words_per_token_real_tokenizer(kind):
    from src.tokenizer_train import load_raw
    tok = load_raw(kind)
    text = "Mommy said: walked, walking!\n  The children's toys -- 1,234 of them -- déjà vu 😊 end"
    e = tok.encode(text, add_special_tokens=False)
    w = words_per_token(text, e.offsets)
    assert w.sum() == count_words(text)


def test_doc_chunking_keeps_all_words():
    lines = ["a b c", "d e", "f", "g h i j"]
    docs = _chunk_lines(lines, target_words=4)
    assert sum(count_words(d) for d in docs) == 10
    assert docs[0] == "a b c\nd e"
    arts = _wiki_articles(["= = = A = = =", "x y", "= = = B = = =", "z"])
    assert len(arts) == 2 and arts[1].startswith("= = = B")


@pytest.mark.skipif(not (PROC_DIR / "train_bpe.npz").exists(), reason="data not prepared")
def test_split_is_disjoint_and_complete():
    from src.data import load_split
    tr, va = load_split("train"), load_split("val")
    ids_tr, ids_va = {d["doc_id"] for d in tr}, {d["doc_id"] for d in va}
    assert not ids_tr & ids_va
    assert sum(d["n_words"] for d in tr) + sum(d["n_words"] for d in va) == 10_000_000


@pytest.mark.skipif(not (PROC_DIR / "train_bpe.npz").exists(), reason="data not prepared")
def test_epoch_stream_deterministic_and_word_exact():
    enc = EncodedSplit.load(PROC_DIR / "train_bpe.npz")
    s1, s2 = EpochStream(enc, 1, 2), EpochStream(enc, 1, 2)
    b1, w1 = s1.blocks(0)
    b2, w2 = s2.blocks(0)
    assert np.array_equal(b1, b2) and np.array_equal(w1, w2)
    # word count of a full epoch == training words minus the dropped tail
    assert int(enc.wpt.sum()) - 2000 <= int(w1.sum()) <= int(enc.wpt.sum())
    b3, _ = s1.blocks(1)
    assert not np.array_equal(b1[:4], b3[:4])
    # both tokenizers use the same document order
    enc_u = EncodedSplit.load(PROC_DIR / "train_unigram.npz")
    assert np.array_equal(EpochStream(enc_u, 1, 2).doc_order(3), s1.doc_order(3))


# ----------------------------------------------------------------------------- tokenizers
@pytest.mark.skipif(not HAVE_TOK, reason="tokenizers not trained yet")
def test_tokenizers_identical_except_model_type():
    from src.tokenizer_train import component_json, load_raw
    b, u = load_raw("bpe"), load_raw("unigram")
    assert component_json(b) == component_json(u)
    assert b.get_vocab_size() == u.get_vocab_size() == VOCAB_SIZE
    jb, ju = json.loads(b.to_str()), json.loads(u.to_str())
    assert jb["model"]["type"] == "BPE" and ju["model"]["type"] == "Unigram"
    cfg_b = json.loads((TOK_DIR / "bpe" / "tokenizer_config.json").read_text())
    cfg_u = json.loads((TOK_DIR / "unigram" / "tokenizer_config.json").read_text())
    for k in ["bos_token", "eos_token", "unk_token", "pad_token", "mask_token", "added_tokens_decoder"]:
        assert cfg_b.get(k) == cfg_u.get(k), k


@pytest.mark.skipif(not HAVE_TOK, reason="tokenizers not trained yet")
@pytest.mark.parametrize("kind", ["bpe", "unigram"])
def test_tokenizer_no_unk(kind):
    from src.tokenizer_train import load_raw
    tok = load_raw(kind)
    e = tok.encode("Ωmega ☃ 漢字 🙂 ñ", add_special_tokens=False)
    assert tok.token_to_id("<unk>") not in e.ids


# ----------------------------------------------------------------------------- losses
def test_distill_equals_ce_when_alpha_one():
    torch.manual_seed(0)
    s = torch.randn(2, 7, 11)
    t = torch.randn(2, 7, 11)
    x = torch.randint(0, 11, (2, 7))
    total, ce, _ = distill_loss(s, t, x, alpha=1.0, temperature=2.0)
    assert torch.allclose(total, ce_loss(s, x))
    assert torch.allclose(total, ce)


def test_kl_zero_when_student_equals_teacher():
    torch.manual_seed(0)
    s = torch.randn(3, 5, 13)
    assert kl_loss(s, s.clone(), 2.0).abs().item() < 1e-6
    assert kl_loss(s, torch.randn(3, 5, 13), 2.0).item() > 0


def test_kl_matches_manual():
    torch.manual_seed(1)
    s, t = torch.randn(2, 4, 6), torch.randn(2, 4, 6)
    T = 2.0
    ps = torch.softmax(s[:, :-1] / T, -1)
    pt = torch.softmax(t[:, :-1] / T, -1)
    manual = (pt * (pt.log() - ps.log())).sum(-1).mean()
    assert torch.allclose(kl_loss(s, t, T), manual, atol=1e-6)


# ----------------------------------------------------------------------------- model / training
def test_student_and_teacher_param_counts():
    st = count_params(build_model("student", 1, 2, 3, seed=0))
    te = count_params(build_model("teacher", 1, 2, 3, seed=0))
    assert 26e6 < st["total"] < 29e6, st
    assert 95e6 < te["total"] < 100e6, te


def test_same_seed_same_init_different_seed_different_init():
    a = build_model("tiny", 1, 2, 3, seed=0, vocab_size=50)
    b = build_model("tiny", 1, 2, 3, seed=0, vocab_size=50)
    c = build_model("tiny", 1, 2, 3, seed=1, vocab_size=50)
    pa, pb, pc = [torch.cat([p.flatten() for p in m.parameters()]) for m in (a, b, c)]
    assert torch.equal(pa, pb) and not torch.equal(pa, pc)


def test_tiny_model_overfits_one_batch():
    torch.manual_seed(0)
    m = build_model("tiny", 1, 2, 3, seed=0, vocab_size=50, dropout=0.0)
    x = torch.randint(5, 50, (4, 32))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    first = None
    for _ in range(300):
        loss = ce_loss(m(input_ids=x).logits, x)
        first = first if first is not None else loss.item()
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1 * first and loss.item() < 0.3, (first, loss.item())


def test_lr_schedule():
    from src.train import lr_at
    assert lr_at(0, 100, 1.0, 10, 0.1) == 0.0
    assert abs(lr_at(10, 100, 1.0, 10, 0.1) - 1.0) < 1e-9
    assert abs(lr_at(100, 100, 1.0, 10, 0.1) - 0.1) < 1e-9
    assert lr_at(50, 100, 1.0, 10, 0.1) < 1.0


def test_checkpoint_schedule():
    assert CHECKPOINT_WORDS[:10] == [i * 10**6 for i in range(1, 11)]
    assert CHECKPOINT_WORDS[10:] == [20 * 10**6, 30 * 10**6, 40 * 10**6, 50 * 10**6]


@pytest.mark.skipif(not HAVE_TOK, reason="tokenizers not trained yet")
@pytest.mark.parametrize("dtype", ["float32", "float16"])
def test_checkpoint_save_load_roundtrip(tmp_path, dtype):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.train import save_checkpoint
    tok = AutoTokenizer.from_pretrained(TOK_DIR / "bpe")
    m = build_model("tiny", tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, seed=0, vocab_size=len(tok))
    m.eval()
    out = tmp_path / "chck_1M"
    save_checkpoint(m, tok, out, {"words_seen": 1}, dtype)
    m2 = AutoModelForCausalLM.from_pretrained(out, dtype=torch.float32).eval()
    tok2 = AutoTokenizer.from_pretrained(out)
    x = torch.tensor([tok.encode("the dog barked at the cat")])
    with torch.no_grad():
        l1, l2 = m(input_ids=x).logits, m2(input_ids=x).logits
    atol = 1e-6 if dtype == "float32" else 5e-2
    assert torch.allclose(l1, l2, atol=atol)
    assert tok2.encode("hello world") == tok.encode("hello world")
    assert m2.transformer.wte.weight.data_ptr() == m2.lm_head.weight.data_ptr()
    assert json.loads((out / "meta.json").read_text())["weights_dtype"] == dtype


@pytest.mark.skipif(not HAVE_TOK, reason="tokenizers not trained yet")
def test_eval_pipeline_loads_our_checkpoint(tmp_path):
    """Our checkpoint layout (run_dir/chck_XM) loads through the official pipeline's loaders."""
    from src.eval_official import resolve_revision_patch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.train import save_checkpoint
    tok = AutoTokenizer.from_pretrained(TOK_DIR / "unigram")
    m = build_model("tiny", tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, seed=0, vocab_size=len(tok))
    run = tmp_path / "run"
    save_checkpoint(m, tok, run / "chck_1M", {"words_seen": 1}, "float16")
    with resolve_revision_patch():
        m2 = AutoModelForCausalLM.from_pretrained(str(run), trust_remote_code=True, revision="chck_1M")
        t2 = AutoTokenizer.from_pretrained(str(run), revision="chck_1M")
    assert m2.dtype == torch.float32
    assert t2.bos_token == "<s>"


# ----------------------------------------------------------------------------- held-out surprisal
@pytest.mark.parametrize("n_tok", [5, 511, 512, 1300])
def test_windows_score_every_token_once(n_tok):
    from src.eval_surprisal import build_windows
    wins = build_windows(np.arange(n_tok) + 10, bos=1)
    scored = []
    for w, start, first in wins:
        assert len(w) <= 512
        scored += list(range(start + first, start + len(w)))
        if start > 0:
            assert first >= 256  # every later-window target has >= 256 tokens of context
    assert scored == list(range(1, n_tok + 1))


def test_token_surprisals_match_full_context_for_short_doc():
    from src.eval_surprisal import token_surprisals
    m = build_model("tiny", 1, 2, 3, seed=0, vocab_size=50).eval()
    doc = np.random.default_rng(0).integers(5, 50, 100)
    s = token_surprisals(m, doc, 1, torch.device("cpu"))
    x = torch.tensor(np.concatenate([[1], doc]))[None]
    with torch.no_grad():
        lp = torch.log_softmax(m(input_ids=x).logits[0, :-1], -1)
    ref = (-lp.gather(-1, x[0, 1:, None]).squeeze(-1) / np.log(2)).numpy()
    assert np.allclose(s, ref, atol=1e-5)


def test_type_key_and_bins():
    from src.eval_surprisal import bin_of, type_key
    assert type_key("Dog.") == "dog" and type_key("\"Hello,") == "hello" and type_key("--") == ""
    assert type_key("don't") == "don't"
    assert bin_of(0) == "0" and bin_of(10) == "1-10" and bin_of(11) == "11-100" and bin_of(1001) == ">1k"


@pytest.mark.skipif(not HAVE_TOK, reason="tokenizers not trained yet")
def test_final_checkpoint_resolves_without_symlink(tmp_path):
    """Windows case: run/final exists but no chck_50M symlink -> still found by evals."""
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from src.common import resolve_ckpt
    from src.eval_official import available_revisions, resolve_revision_patch
    from src.train import save_checkpoint
    tok = AutoTokenizer.from_pretrained(TOK_DIR / "bpe")
    m = build_model("tiny", tok.bos_token_id, tok.eos_token_id, tok.pad_token_id, seed=0, vocab_size=len(tok))
    run = tmp_path / "run"
    save_checkpoint(m, tok, run / "final", {"words_seen": 1}, "float32")
    save_checkpoint(m, tok, run / "chck_1M", {"words_seen": 1}, "float16")
    assert resolve_ckpt(run, "chck_50M") == run / "final"
    assert resolve_ckpt(run, "chck_2M") is None
    assert available_revisions(run) == ["chck_1M", "chck_50M"]
    with resolve_revision_patch():
        m2 = AutoModelForCausalLM.from_pretrained(str(run), revision="chck_50M")
    assert m2.dtype == torch.float32


def test_best_device_override():
    from src.common import best_device
    assert best_device("cpu").type == "cpu"
