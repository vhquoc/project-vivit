"""JAX video-batch augmentation."""

from __future__ import annotations

import jax
import jax.numpy as jnp


def augment_video_batch(videos: jax.Array, rng: jax.Array) -> jax.Array:
    """Apply one consistent random spatial/color transform per video clip."""
    videos = videos.astype(jnp.float32) / 255.0
    flip_rng, contrast_rng, brightness_rng, saturation_rng = jax.random.split(
        rng,
        4,
    )
    flip = jax.random.bernoulli(
        flip_rng,
        0.5,
        (videos.shape[0], 1, 1, 1, 1),
    )
    videos = jnp.where(flip, jnp.flip(videos, axis=3), videos)

    contrast = jax.random.uniform(
        contrast_rng,
        (videos.shape[0], 1, 1, 1, 1),
        minval=0.8,
        maxval=1.2,
    )
    channel_mean = jnp.mean(videos, axis=(1, 2, 3), keepdims=True)
    videos = (videos - channel_mean) * contrast + channel_mean

    brightness = jax.random.uniform(
        brightness_rng,
        (videos.shape[0], 1, 1, 1, 1),
        minval=-0.1,
        maxval=0.1,
    )
    videos = videos + brightness

    saturation = jax.random.uniform(
        saturation_rng,
        (videos.shape[0], 1, 1, 1, 1),
        minval=0.8,
        maxval=1.2,
    )
    grayscale = jnp.sum(
        videos * jnp.asarray([0.299, 0.587, 0.114]),
        axis=-1,
        keepdims=True,
    )
    videos = grayscale + saturation * (videos - grayscale)
    return jnp.clip(videos, 0.0, 1.0) * 2.0 - 1.0
