"""Check that this machine's data/processed is byte-identical to the reference (Mac) build.

    python scripts/verify_data.py           # compare with data_checksums.json
    python scripts/verify_data.py --write   # (re)write data_checksums.json from this machine
Hashes the raw corpus files, the split (doc ids + word counts) and the token arrays.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import PROC_DIR, RAW_DIR, SOURCE_FILES  # noqa: E402


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def compute() -> dict:
    out = {}
    for f in SOURCE_FILES:
        out[f"raw/{f}"] = sha((RAW_DIR / f).read_bytes())
    for split in ["train", "val"]:
        rows = [json.loads(l) for l in open(PROC_DIR / f"{split}.jsonl", encoding="utf-8")]
        out[f"split/{split}"] = sha(json.dumps([[r["doc_id"], r["n_words"]] for r in rows]).encode())
        for kind in ["bpe", "unigram"]:
            z = np.load(PROC_DIR / f"{split}_{kind}.npz")
            for k in ["tokens", "wpt", "doc_offsets"]:
                out[f"{split}_{kind}/{k}"] = sha(np.ascontiguousarray(z[k]).astype(z[k].dtype.newbyteorder("<")).tobytes())
    for kind in ["bpe", "unigram"]:
        out[f"tokenizers/{kind}"] = sha((ROOT / "tokenizers" / kind / "tokenizer.json").read_bytes())
    return out


if __name__ == "__main__":
    ref = ROOT / "data_checksums.json"
    cur = compute()
    if "--write" in sys.argv:
        ref.write_text(json.dumps(cur, indent=2))
        print("wrote", ref)
        sys.exit(0)
    want = json.loads(ref.read_text())
    bad = [k for k in want if cur.get(k) != want[k]]
    print("DATA IDENTICAL to reference" if not bad else f"MISMATCH in {bad}")
    sys.exit(1 if bad else 0)
