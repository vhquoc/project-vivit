"""Train the ViViT Factorised Encoder on the local Kinetics sample manifest."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import flax
import jax
import jax.numpy as jnp
import numpy as np
import optax
from scenic.model_lib.base_models import model_utils

from app.training.augmentation import augment_video_batch
from app.training.data import load_video, read_manifest, sample_path, split_by_class
from app.training.model import build_model


def _write_json(path: Path, value: Any) -> None:
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(value, output_file, indent=2)
        output_file.write("\n")
    temporary_path.replace(path)


def _classification_metrics(
    logits: jax.Array,
    labels: jax.Array,
    mask: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    targets = jax.nn.one_hot(labels, logits.shape[-1])
    losses = model_utils.weighted_unnormalized_softmax_cross_entropy(
        logits,
        targets,
        weights=mask,
    )
    correct = model_utils.weighted_correctly_classified(
        logits,
        targets,
        weights=mask,
    )
    loss = jnp.sum(losses) / jnp.maximum(jnp.sum(mask), 1)
    return loss, jnp.sum(correct)


def train(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    np.random.seed(args.seed)

    data_dir = Path(args.data_dir).resolve()
    manifest_path = Path(args.manifest).resolve()
    rows = read_manifest(manifest_path, args.max_videos)
    labels_by_name = {
        name: index for index, name in enumerate(sorted({row["label"].strip() for row in rows}))
    }

    videos = []
    labels = []
    for row in rows:
        video_path = sample_path(data_dir, row["file"])
        videos.append(load_video(video_path, args.num_frames, args.image_size))
        labels.append(labels_by_name[row["label"].strip()])

    train_indices, validation_indices = split_by_class(
        labels,
        args.validation_fraction,
        args.seed,
    )
    if not len(train_indices):
        raise ValueError("The training split is empty")

    videos = np.stack(videos)
    labels_array = np.asarray(labels, dtype=np.int32)
    num_classes = len(labels_by_name)
    model = build_model(
        num_classes,
        args.num_frames,
        args.hidden_size,
        args.num_heads,
        args.spatial_layers,
        args.temporal_layers,
        args.dropout,
    )

    rng = jax.random.PRNGKey(args.seed)
    rng, init_rng = jax.random.split(rng)
    sample_input = jnp.zeros(
        (1, args.num_frames, args.image_size, args.image_size, 3),
        dtype=jnp.float32,
    )
    variables = model.init(init_rng, sample_input, train=False)
    params = variables["params"]
    optimizer = optax.adamw(args.learning_rate, weight_decay=args.weight_decay)
    optimizer_state = optimizer.init(params)

    @jax.jit
    def train_step(
        current_params: Any,
        current_optimizer_state: Any,
        batch_videos: jax.Array,
        batch_labels: jax.Array,
        batch_mask: jax.Array,
        dropout_rng: jax.Array,
    ) -> tuple[Any, Any, jax.Array, jax.Array]:
        def loss_fn(model_params: Any) -> tuple[jax.Array, jax.Array]:
            augmentation_rng, model_rng = jax.random.split(dropout_rng)
            batch_videos_float = augment_video_batch(
                batch_videos,
                augmentation_rng,
            )
            logits = model.apply(
                {"params": model_params},
                batch_videos_float,
                train=True,
                rngs={"dropout": model_rng},
            )
            loss, correct = _classification_metrics(
                logits,
                batch_labels,
                batch_mask,
            )
            return loss, correct

        (loss, correct), gradients = jax.value_and_grad(loss_fn, has_aux=True)(
            current_params
        )
        updates, current_optimizer_state = optimizer.update(
            gradients,
            current_optimizer_state,
            current_params,
        )
        current_params = optax.apply_updates(current_params, updates)
        return current_params, current_optimizer_state, loss, correct

    @jax.jit
    def eval_step(
        current_params: Any,
        batch_videos: jax.Array,
        batch_labels: jax.Array,
        batch_mask: jax.Array,
    ) -> tuple[jax.Array, jax.Array]:
        logits = model.apply(
            {"params": current_params},
            batch_videos.astype(jnp.float32) / 127.5 - 1.0,
            train=False,
        )
        loss, correct = _classification_metrics(
            logits,
            batch_labels,
            batch_mask,
        )
        return loss, correct

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    history = []
    best_loss = float("inf")

    for epoch in range(args.epochs):
        epoch_rng = np.random.default_rng(args.seed + epoch)
        shuffled_indices = train_indices.copy()
        epoch_rng.shuffle(shuffled_indices)
        train_loss_total = 0.0
        train_correct_total = 0.0
        train_count = 0

        for start in range(0, len(shuffled_indices), args.batch_size):
            batch_indices = shuffled_indices[start : start + args.batch_size]
            actual_batch_size = len(batch_indices)
            batch_videos = videos[batch_indices]
            batch_labels = labels_array[batch_indices]
            batch_mask = np.ones(actual_batch_size, dtype=np.float32)
            if actual_batch_size < args.batch_size:
                pad_count = args.batch_size - actual_batch_size
                batch_videos = np.concatenate(
                    [batch_videos, np.repeat(batch_videos[-1:], pad_count, axis=0)]
                )
                batch_labels = np.concatenate(
                    [batch_labels, np.repeat(batch_labels[-1:], pad_count, axis=0)]
                )
                batch_mask = np.pad(batch_mask, (0, pad_count))

            rng, dropout_rng = jax.random.split(rng)
            params, optimizer_state, loss, correct = train_step(
                params,
                optimizer_state,
                jnp.asarray(batch_videos),
                jnp.asarray(batch_labels),
                jnp.asarray(batch_mask),
                dropout_rng,
            )
            train_loss_total += float(loss) * actual_batch_size
            train_correct_total += float(correct)
            train_count += actual_batch_size

        epoch_result = {
            "epoch": epoch + 1,
            "train_loss": train_loss_total / train_count,
            "train_accuracy": train_correct_total / train_count,
        }

        if len(validation_indices):
            validation_loss_total = 0.0
            validation_correct_total = 0.0
            validation_count = 0
            for start in range(0, len(validation_indices), args.batch_size):
                batch_indices = validation_indices[start : start + args.batch_size]
                actual_batch_size = len(batch_indices)
                batch_videos = videos[batch_indices]
                batch_labels = labels_array[batch_indices]
                batch_mask = np.ones(actual_batch_size, dtype=np.float32)
                if actual_batch_size < args.batch_size:
                    pad_count = args.batch_size - actual_batch_size
                    batch_videos = np.concatenate(
                        [batch_videos, np.repeat(batch_videos[-1:], pad_count, axis=0)]
                    )
                    batch_labels = np.concatenate(
                        [batch_labels, np.repeat(batch_labels[-1:], pad_count, axis=0)]
                    )
                    batch_mask = np.pad(batch_mask, (0, pad_count))
                loss, correct = eval_step(
                    params,
                    jnp.asarray(batch_videos),
                    jnp.asarray(batch_labels),
                    jnp.asarray(batch_mask),
                )
                validation_loss_total += float(loss) * actual_batch_size
                validation_correct_total += float(correct)
                validation_count += actual_batch_size
            epoch_result["validation_loss"] = validation_loss_total / validation_count
            epoch_result["validation_accuracy"] = (
                validation_correct_total / validation_count
            )
            selection_loss = epoch_result["validation_loss"]
        else:
            selection_loss = epoch_result["train_loss"]

        history.append(epoch_result)
        print(json.dumps(epoch_result), flush=True)

        checkpoint_path = output_dir / "last.msgpack"
        temporary_checkpoint = checkpoint_path.with_suffix(".msgpack.tmp")
        temporary_checkpoint.write_bytes(flax.serialization.to_bytes(params))
        temporary_checkpoint.replace(checkpoint_path)

        if selection_loss < best_loss:
            best_loss = selection_loss
            best_path = output_dir / "best.msgpack"
            temporary_best = best_path.with_suffix(".msgpack.tmp")
            temporary_best.write_bytes(flax.serialization.to_bytes(params))
            temporary_best.replace(best_path)

    _write_json(output_dir / "labels.json", labels_by_name)
    _write_json(output_dir / "training_metrics.json", history)
    _write_json(
        output_dir / "training_config.json",
        {
            "num_classes": num_classes,
            "class_to_index": labels_by_name,
            "num_frames": args.num_frames,
            "image_size": args.image_size,
            "hidden_size": args.hidden_size,
            "num_heads": args.num_heads,
            "spatial_layers": args.spatial_layers,
            "temporal_layers": args.temporal_layers,
            "dropout": args.dropout,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "augmentation": "clipwise_horizontal_flip_color_jitter",
            "seed": args.seed,
            "train_examples": len(train_indices),
            "validation_examples": len(validation_indices),
        },
    )
    print(f"Training artifacts saved to {output_dir}", flush=True)

