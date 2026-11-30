"""Shared constants and paths for the LIGN 167 Group 16 project.

Everything that must be identical across runs lives here so it can't drift.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
PROC_DIR = DATA_DIR / "processed"
TOK_DIR = ROOT / "tokenizers"
RUNS_DIR = ROOT / "runs"
RESULTS_DIR = ROOT / "results"
EVAL_REPO = ROOT / "external" / "babylm-eval" / "strict"

# Corpus (BabyLM 2026 Strict-Small, detoxified 10M words)
DATASET_ID = "BabyLM-community/BabyLM-2026-Strict-Small"
DATASET_REVISION = "c92ab16b4f08858304b0815706065b3354d8fc0a"
SOURCE_FILES = [
    "bnc_spoken.train.txt",
    "childes.train.txt",
    "gutenberg.train.txt",
    "open_subtitles.train.txt",
    "simple_wiki.train.txt",
    "switchboard.train.txt",
]

# Split / data order
SPLIT_SEED = 1234          # chooses held-out validation documents
VAL_FRACTION = 0.02        # ~2% of documents
DOC_TARGET_WORDS = 1000    # pseudo-document size for files without document markers
DATA_ORDER_SEED = 4321     # one fixed data-order seed for every run

# Tokenizers
VOCAB_SIZE = 16384
SPECIAL_TOKENS = ["<unk>", "<s>", "</s>", "<pad>", "<mask>"]  # same as the official baseline
BOS, EOS, PAD = "<s>", "</s>", "<pad>"

# Model / training
SEQ_LEN = 512
N_EPOCHS = 5
MAX_WORDS_PER_MODEL = 50_000_000
MAX_WORDS_TEACHER_PLUS_STUDENT = 100_000_000

# Checkpoints (in words): every 1M up to 10M, then every 10M up to 50M
CHECKPOINT_WORDS = [i * 1_000_000 for i in range(1, 11)] + [i * 10_000_000 for i in range(2, 6)]


def count_words(text: str) -> int:
    """Whitespace-separated words: the single definition of a 'word' for all budgets."""
    return len(text.split())


def ckpt_name(words: int) -> str:
    """Official BabyLM revision naming: chck_<N>M."""
    return f"chck_{words // 1_000_000}M"
