"""Inference helpers for trained ViViT Factorised Encoder checkpoints."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import flax
import jax
import jax.numpy as jnp
import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_SRC_ROOT = _PROJECT_ROOT / "src"
_VIVIT_ROOT = _SRC_ROOT / "ViViT"
for _path in (_SRC_ROOT, _VIVIT_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from app.training.data import load_video  # noqa: E402
from app.training.model import build_model  # noqa: E402


class ViViTVideoAnalyzer:
    """Load a trained ViViT checkpoint and classify uploaded video files."""

    def __init__(self, model_dir: Path) -> None:
        self.model_dir = model_dir
        checkpoint_path = model_dir / "best.msgpack"
        config_path = model_dir / "training_config.json"
        labels_path = model_dir / "labels.json"
        missing = [
            str(path)
            for path in (checkpoint_path, config_path, labels_path)
            if not path.is_file()
        ]
        if missing:
            raise FileNotFoundError(
                "A trained ViViT checkpoint is required. Missing: "
                + ", ".join(missing)
                + ". Train the model with src\\backend\\app\\training first."
            )

        with config_path.open("r", encoding="utf-8") as config_file:
            self.config: dict[str, Any] = json.load(config_file)
        with labels_path.open("r", encoding="utf-8") as labels_file:
            self.labels: dict[str, int] = json.load(labels_file)

        if not self.labels:
            raise ValueError(f"No class labels found in {labels_path}")
        if sorted(self.labels.values()) != list(range(len(self.labels))):
            raise ValueError("Class indices in labels.json must be contiguous from zero")

        self.labels_by_index = [
            label
            for label, _ in sorted(self.labels.items(), key=lambda item: item[1])
        ]
        if self.config.get("num_classes") != len(self.labels):
            raise ValueError("Model class count does not match labels.json")

        self.model = build_model(
            num_classes=self.config["num_classes"],
            num_frames=self.config["num_frames"],
            hidden_size=self.config["hidden_size"],
            num_heads=self.config["num_heads"],
            spatial_layers=self.config["spatial_layers"],
            temporal_layers=self.config["temporal_layers"],
            dropout_rate=self.config.get("dropout", 0.0),
        )
        init_rng = jax.random.PRNGKey(0)
        example = jnp.zeros(
            (
                1,
                self.config["num_frames"],
                self.config["image_size"],
                self.config["image_size"],
                3,
            ),
            dtype=jnp.float32,
        )
        template = self.model.init(init_rng, example, train=False)["params"]
        self.params = flax.serialization.from_bytes(
            template,
            checkpoint_path.read_bytes(),
        )

    def analyze(self, video_path: Path, top_k: int = 5) -> dict[str, Any]:
        frames = load_video(
            video_path,
            num_frames=self.config["num_frames"],
            image_size=self.config["image_size"],
        )
        inputs = jnp.asarray(frames[None], dtype=jnp.float32) / 127.5 - 1.0
        logits = self.model.apply({"params": self.params}, inputs, train=False)
        probabilities = np.asarray(jax.device_get(jax.nn.softmax(logits[0])))
        count = min(top_k, len(self.labels_by_index))
        best_indices = np.argsort(probabilities)[-count:][::-1]

        predictions = [
            {
                "label": self.labels_by_index[int(index)],
                "confidence": float(probabilities[index]),
            }
            for index in best_indices
        ]
        return {
            "prediction": predictions[0],
            "predictions": predictions,
            "sampled_frames": int(frames.shape[0]),
            "model_classes": len(self.labels_by_index),
        }
