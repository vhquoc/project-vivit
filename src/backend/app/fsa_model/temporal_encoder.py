"""Temporal encoder backed by the Scenic ViViT implementation."""

from __future__ import annotations

import flax.linen as nn
import jax.numpy as jnp
import ml_collections

from scenic.projects.vivit.model import Encoder


class TemporalEncoder(nn.Module):
    """Apply the ViViT temporal Encoder to frame representations."""

    hidden_size: int
    mlp_dim: int
    num_layers: int
    num_heads: int
    attention_config: ml_collections.ConfigDict
    num_classes: int | None = None
    dropout_rate: float = 0.0
    attention_dropout_rate: float = 0.0
    stochastic_droplayer_rate: float = 0.0
    dtype: jnp.dtype = jnp.float32
    pool: str = "cls"

    @nn.compact
    def __call__(
        self,
        frame_representations: jnp.ndarray,
        *,
        train: bool,
    ) -> jnp.ndarray:
        if frame_representations.ndim != 3:
            raise ValueError(
                "Expected frame representations shaped [B,T,C], "
                f"got {frame_representations.shape}"
            )
        if frame_representations.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected hidden dimension {self.hidden_size}, "
                f"got {frame_representations.shape[-1]}"
            )
        if self.pool not in ("cls", "gap"):
            raise ValueError("pool must be 'cls' or 'gap'")

        tokens = frame_representations
        if self.pool == "cls":
            cls_token = self.param(
                "cls_TemporalTransformer",
                nn.initializers.zeros,
                (1, 1, self.hidden_size),
                tokens.dtype,
            )
            cls_token = jnp.tile(cls_token, [tokens.shape[0], 1, 1])
            tokens = jnp.concatenate([cls_token, tokens], axis=1)

        tokens = Encoder(
            temporal_dims=None,
            mlp_dim=self.mlp_dim,
            num_layers=self.num_layers,
            num_heads=self.num_heads,
            attention_config=self.attention_config,
            dropout_rate=self.dropout_rate,
            attention_dropout_rate=self.attention_dropout_rate,
            stochastic_droplayer_rate=self.stochastic_droplayer_rate,
            dtype=self.dtype,
            positional_embedding="learned_1d",
            normalise_output=True,
            name="TemporalTransformer",
        )(tokens, train=train)

        representation = tokens[:, 0] if self.pool == "cls" else jnp.mean(tokens, axis=1)
        if self.num_classes is not None:
            representation = nn.Dense(
                self.num_classes,
                name="classification_head",
                kernel_init=nn.initializers.xavier_uniform(),
            )(representation)
        return representation
