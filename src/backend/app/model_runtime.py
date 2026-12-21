"""Model paths, readiness, startup training, and analyzer access."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from functools import lru_cache
from pathlib import Path

from app.inference import ViViTVideoAnalyzer

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = Path(
    os.environ.get(
        "VIVIT_MODEL_DIR",
        str(_PROJECT_ROOT / "data" / "models" / "vivit_factorised_encoder"),
    )
).resolve()
_logger = logging.getLogger(__name__)


def model_is_ready() -> bool:
    required_files = (
        MODEL_DIR / "best.msgpack",
        MODEL_DIR / "training_config.json",
        MODEL_DIR / "labels.json",
    )
    return all(path.is_file() for path in required_files)


def auto_train_if_enabled() -> None:
    auto_train = os.environ.get("VIVIT_AUTO_TRAIN", "1").strip().lower()
    if auto_train in {"0", "false", "no", "off"}:
        return
    if model_is_ready():
        return

    source_root = _PROJECT_ROOT / "src" / "backend"
    command = [
        sys.executable,
        "-m",
        "app.training",
        "--output-dir",
        str(MODEL_DIR),
    ]
    _logger.info("Model not found. Starting automatic training.")
    try:
        subprocess.run(
            command,
            cwd=source_root,
            check=True,
        )
    except subprocess.CalledProcessError:
        _logger.exception("Automatic training failed")


@lru_cache(maxsize=1)
def get_analyzer() -> ViViTVideoAnalyzer:
    return ViViTVideoAnalyzer(MODEL_DIR)
