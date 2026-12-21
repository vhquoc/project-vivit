"""Standard ViViT Model 3: Factorised Encoder."""

from __future__ import annotations

from typing import Optional

import flax.linen as nn
import jax.numpy as jnp
import ml_collections

from scenic.model_lib.layers import nn_layers

from .spatial_encoder import SpatialEncoder
from .temporal_encoder import TemporalEncoder


class ViViTFactorisedEncoder(nn.Module):
    """ViViT Factorised Encoder for video classification.

    The input is first embedded into spatial-temporal tokens. A spatial
    Transformer encodes each frame independently, then a temporal Transformer
    encodes the sequence of frame representations.
    """

    num_classes: int
    spatial_mlp_dim: int
    spatial_num_layers: int
    spatial_num_heads: int
    temporal_mlp_dim: int
    temporal_num_layers: int
    temporal_num_heads: int
    patches: ml_collections.ConfigDict
    hidden_size: int
    temporal_encoding_config: ml_collections.ConfigDict
    attention_config: ml_collections.ConfigDict
    representation_size: Optional[int] = None
    dropout_rate: float = 0.0
    attention_dropout_rate: float = 0.0
    stochastic_droplayer_rate: float = 0.0
    classifier: str = "token"
    return_prelogits: bool = False
    dtype: jnp.dtype = jnp.float32

    @nn.compact
    def __call__(
        self,
        video: jnp.ndarray,
        *,
        train: bool,
        debug: bool = False,
    ) -> jnp.ndarray:
        del debug
        if self.classifier not in ("token", "gap"):
            raise ValueError("classifier must be 'token' or 'gap'")

        spatial_pool = "cls" if self.classifier == "token" else "gap"
        temporal_pool = "cls" if self.classifier == "token" else "gap"

        frame_representations = SpatialEncoder(
            hidden_size=self.hidden_size,
            patches=self.patches,
            temporal_encoding_config=self.temporal_encoding_config,
            mlp_dim=self.spatial_mlp_dim,
            num_layers=self.spatial_num_layers,
            num_heads=self.spatial_num_heads,
            attention_config=self.attention_config,
            dropout_rate=self.dropout_rate,
            attention_dropout_rate=self.attention_dropout_rate,
            stochastic_droplayer_rate=self.stochastic_droplayer_rate,
            dtype=self.dtype,
            pool=spatial_pool,
            name="SpatialEncoder",
        )(video, train=train)

        representation = TemporalEncoder(
            hidden_size=self.hidden_size,
            mlp_dim=self.temporal_mlp_dim,
            num_layers=self.temporal_num_layers,
            num_heads=self.temporal_num_heads,
            attention_config=self.attention_config,
            num_classes=None,
            dropout_rate=self.dropout_rate,
            attention_dropout_rate=self.attention_dropout_rate,
            stochastic_droplayer_rate=self.stochastic_droplayer_rate,
            dtype=self.dtype,
            pool=temporal_pool,
            name="TemporalEncoder",
        )(frame_representations, train=train)

        if self.representation_size is not None:
            representation = nn.Dense(
                self.representation_size,
                name="pre_logits",
            )(representation)
            representation = nn.tanh(representation)
        else:
            representation = nn_layers.IdentityLayer(name="pre_logits")(
                representation
            )

        if self.return_prelogits:
            return representation

        return nn.Dense(
            self.num_classes,
            kernel_init=nn.initializers.zeros,
            name="output_projection",
        )(representation)
