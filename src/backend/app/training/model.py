"""Construction of the project's ViViT Factorised Encoder."""

from __future__ import annotations

import ml_collections

from app.fsa_model import ViViTFactorisedEncoder


def build_model(
    num_classes: int,
    num_frames: int,
    hidden_size: int,
    num_heads: int,
    spatial_layers: int,
    temporal_layers: int,
    dropout_rate: float,
) -> ViViTFactorisedEncoder:
    if num_frames % 2:
        raise ValueError("--num-frames must be divisible by 2 for 16x16x2 patches")
    if hidden_size % num_heads:
        raise ValueError("--hidden-size must be divisible by --num-heads")

    patches = ml_collections.ConfigDict({"size": (16, 16, 2)})
    temporal_encoding = ml_collections.ConfigDict({
        "method": "3d_conv",
        "kernel_init_method": "central_frame_initializer",
    })
    attention = ml_collections.ConfigDict({"type": "factorized_encoder"})
    return ViViTFactorisedEncoder(
        num_classes=num_classes,
        spatial_mlp_dim=hidden_size * 4,
        spatial_num_layers=spatial_layers,
        spatial_num_heads=num_heads,
        temporal_mlp_dim=hidden_size * 4,
        temporal_num_layers=temporal_layers,
        temporal_num_heads=num_heads,
        patches=patches,
        hidden_size=hidden_size,
        temporal_encoding_config=temporal_encoding,
        attention_config=attention,
        dropout_rate=dropout_rate,
        attention_dropout_rate=dropout_rate,
        classifier="token",
    )
