"""Project paths and local ViViT package imports."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[4]
SRC_ROOT = PROJECT_ROOT / "src"
VIVIT_ROOT = SRC_ROOT / "ViViT"

for _path in (SRC_ROOT, VIVIT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))
