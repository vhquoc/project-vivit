"""Manifest loading and video preprocessing for local training data."""

from __future__ import annotations

import csv
import math
import random
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageOps


def read_manifest(
    manifest_path: Path,
    max_videos: int | None = None,
) -> list[dict[str, str]]:
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {manifest_path}")

    with manifest_path.open("r", encoding="utf-8-sig", newline="") as manifest_file:
        rows = list(csv.DictReader(manifest_file))

    required_columns = {"label", "file"}
    if not rows or not required_columns.issubset(rows[0]):
        raise ValueError(
            f"Manifest must contain rows with columns {sorted(required_columns)}"
        )

    rows = [row for row in rows if row["label"].strip() and row["file"].strip()]
    if not rows:
        raise ValueError(f"No labeled video rows found in {manifest_path}")

    random.Random(0).shuffle(rows)
    if max_videos is not None:
        if max_videos < 1:
            raise ValueError("--max-videos must be positive")
        rows = rows[:max_videos]
    return rows


def sample_path(data_dir: Path, filename: str) -> Path:
    path = (data_dir / filename).resolve()
    if not path.is_relative_to(data_dir.resolve()):
        raise ValueError(f"Manifest video path escapes the dataset directory: {filename}")
    if not path.is_file():
        raise FileNotFoundError(f"Video listed in manifest was not found: {path}")
    return path


def resize_frame(frame: np.ndarray, image_size: int) -> np.ndarray:
    if frame.ndim == 2:
        frame = np.repeat(frame[..., None], 3, axis=-1)
    if frame.ndim != 3 or frame.shape[-1] < 3:
        raise ValueError(f"Expected an RGB video frame, got shape {frame.shape}")

    image = Image.fromarray(frame[..., :3].astype(np.uint8, copy=False))
    image = ImageOps.fit(
        image.convert("RGB"),
        (image_size, image_size),
        method=Image.Resampling.BICUBIC,
    )
    return np.asarray(image)


def load_video(path: Path, num_frames: int, image_size: int) -> np.ndarray:
    """Decode a video and return uniformly sampled [T,H,W,C] uint8 frames."""
    resized_frames = []
    with imageio.get_reader(str(path), format="ffmpeg") as reader:
        for frame in reader:
            resized_frames.append(resize_frame(frame, image_size))

    if not resized_frames:
        raise ValueError(f"No frames could be decoded from {path}")

    indices = np.linspace(
        0,
        len(resized_frames) - 1,
        num=num_frames,
        dtype=np.int64,
    )
    return np.stack([resized_frames[index] for index in indices])


def split_by_class(
    labels: list[int],
    validation_fraction: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    train_indices = []
    validation_indices = []
    labels_array = np.asarray(labels)

    for label in sorted(set(labels)):
        class_indices = np.flatnonzero(labels_array == label)
        rng.shuffle(class_indices)
        validation_count = (
            min(
                len(class_indices) - 1,
                max(1, math.ceil(len(class_indices) * validation_fraction)),
            )
            if len(class_indices) > 1
            else 0
        )
        validation_indices.extend(class_indices[:validation_count].tolist())
        train_indices.extend(class_indices[validation_count:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(validation_indices)
    return np.asarray(train_indices), np.asarray(validation_indices)
