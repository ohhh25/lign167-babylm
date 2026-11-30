"""Fetch everything that is not in git, at pinned versions:  python scripts/download.py

- corpus  -> data/raw/                      (BabyLM-2026-Strict-Small @ pinned revision)
- official eval code -> external/babylm-eval (git clone, checkout pinned commit)
- official eval data -> external/babylm-eval/strict/evaluation_data (pinned revision)
- reference baselines repo -> external/babylm-baselines (not needed to run anything)
"""
import subprocess
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.common import DATASET_ID, DATASET_REVISION, EVAL_REPO  # noqa: E402

EVAL_COMMIT = "6f825c291e2c4c78ad33b1935fd64d45f52642dc"
EVAL_DATA_REV = "8d52da9424a9ff30b9e8266c4f751aba9c504233"

snapshot_download(DATASET_ID, repo_type="dataset", revision=DATASET_REVISION, local_dir=ROOT / "data" / "raw")
ext = ROOT / "external"
ext.mkdir(exist_ok=True)
if not (ext / "babylm-eval").exists():
    subprocess.check_call(["git", "clone", "https://github.com/babylm-org/babylm-eval.git"], cwd=ext)
subprocess.check_call(["git", "checkout", "-q", EVAL_COMMIT], cwd=ext / "babylm-eval")
if not (ext / "babylm-baselines").exists():
    subprocess.call(["git", "clone", "--depth", "1", "https://github.com/babylm-org/babylm-baselines.git"], cwd=ext)
snapshot_download("BabyLM-community/BabyLM-2026-Strict-Evals", repo_type="dataset", revision=EVAL_DATA_REV,
                  local_dir=EVAL_REPO)
print("downloads OK")
