# Modified for Joi Avatar, with external model paths and a single-GPU runtime.
"""Keep model data external to this checkout. Import code only from the checkout."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = Path(os.getenv("JOI_MODEL_ROOT", ROOT.parent / "joi-avatar-models")).expanduser().resolve()
MODELS_DIR = MODEL_ROOT / "models"
H3_MODEL_DIR = MODELS_DIR / "MiniMax-H3"
WGT_DIR = MODEL_ROOT / "weights"
CACHE_DIR = Path(os.getenv("H3_CACHE_DIR", MODEL_ROOT / "cache/validation")).resolve()
GGUF_PATH = MODELS_DIR / "Qwen3-VL-32B-Instruct-Q4_K_M.gguf"


def setup_sys_path():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
