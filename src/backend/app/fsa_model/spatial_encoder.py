"""Spatial encoder backed by the Scenic ViViT implementation."""

from __future__ import annotations

import flax.linen as nn
import jax
import jax.numpy as jnp
import ml_collections

from scenic.projects.vivit.model import Encoder, temporal_encode


class SpatialEncoder(nn.Module):
    """Apply the ViViT spatial Encoder independently to every frame."""

    hidden_size: int
    patches: ml_collections.ConfigDict
    temporal_encoding_config: ml_collections.ConfigDict
    mlp_dim: int
    num_layers: int
    num_heads: int
    attention_config: ml_collections.ConfigDict
    dropout_rate: float = 0.0
    attention_dropout_rate: float = 0.0
    stochastic_droplayer_rate: float = 0.0
    dtype: jnp.dtype = jnp.float32
    pool: str = "cls"

    @nn.compact
    def __call__(self, video: jnp.ndarray, *, train: bool) -> jnp.ndarray:
        if video.ndim != 5:
            raise ValueError(
                f"Expected video shape [B,T,H,W,C], got {video.shape}"
            )
        if self.pool not in ("cls", "gap"):
            raise ValueError("pool must be 'cls' or 'gap'")

        tokens, _ = temporal_encode(
            video,
            self.temporal_encoding_config,
            self.patches,
            self.hidden_size,
            return_1d=False,
        )
        batch_size, num_frames, height, width, hidden_size = tokens.shape
        tokens = tokens.reshape(
            batch_size,
            num_frames,
            height * width,
            hidden_size,
        )

        cls_token = None
        if self.pool == "cls":
            cls_token = self.param(
                "cls_SpatialTransformer",
                nn.initializers.zeros,
                (1, 1, hidden_size),
                tokens.dtype,
            )
            cls_token = jnp.tile(cls_token, [batch_size, 1, 1])

        def encode_frame(frame_tokens: jnp.ndarray) -> jnp.ndarray:
            if self.pool == "cls":
                frame_tokens = jnp.concatenate([cls_token, frame_tokens], axis=1)
            frame_tokens = Encoder(
                temporal_dims=None,
                mlp_dim=self.mlp_dim,
                num_layers=self.num_layers,
                num_heads=self.num_heads,
                attention_config=self.attention_config,
                dropout_rate=self.dropout_rate,
                attention_dropout_rate=self.attention_dropout_rate,
                stochastic_droplayer_rate=self.stochastic_droplayer_rate,
                dtype=self.dtype,
                name="SpatialTransformer",
            )(frame_tokens, train=train)
            if self.pool == "cls":
                return frame_tokens[:, 0]
            return jnp.mean(frame_tokens, axis=1)

        frame_representations = jax.vmap(
            encode_frame,
            in_axes=1,
            out_axes=1,
        )(tokens)
        if frame_representations.shape != (
            batch_size,
            num_frames,
            hidden_size,
        ):
            raise RuntimeError(
                "Unexpected spatial encoder output shape: "
                f"{frame_representations.shape}"
            )
        return frame_representations
