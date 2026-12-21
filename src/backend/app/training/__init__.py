"""Training utilities and CLI for the local ViViT model."""

from app.training.paths import PROJECT_ROOT, SRC_ROOT, VIVIT_ROOT
from app.training.data import load_video, read_manifest, sample_path, split_by_class
from app.training.engine import train
from app.training.model import build_model

__all__ = [
    "PROJECT_ROOT",
    "SRC_ROOT",
    "VIVIT_ROOT",
    "build_model",
    "load_video",
    "read_manifest",
    "sample_path",
    "split_by_class",
    "train",
]
