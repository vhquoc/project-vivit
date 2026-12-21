"""Command-line interface for training the local ViViT model."""

from __future__ import annotations

import argparse
from pathlib import Path

from app.training.engine import train
from app.training.paths import PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the ViViT Factorised Encoder on the local Kinetics sample manifest."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "kinetics400_samples",
        help="Directory containing the manifest's MP4 files.",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=PROJECT_ROOT / "data" / "kinetics400_samples" / "manifest.csv",
        help="CSV file with label and file columns.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "data" / "models" / "vivit_factorised_encoder",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--num-frames", type=int, default=16)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--hidden-size", type=int, default=192)
    parser.add_argument("--num-heads", type=int, default=6)
    parser.add_argument("--spatial-layers", type=int, default=4)
    parser.add_argument("--temporal-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--validation-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--max-videos",
        type=int,
        help="Optionally limit the shuffled manifest for a quick smoke test.",
    )
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1:
        parser.error("--epochs and --batch-size must be positive")
    if args.num_frames < 2 or args.image_size < 16:
        parser.error("--num-frames must be >= 2 and --image-size must be >= 16")
    if not 0.0 <= args.validation_fraction < 1.0:
        parser.error("--validation-fraction must be in [0, 1)")
    return args


def main() -> None:
    train(parse_args())
