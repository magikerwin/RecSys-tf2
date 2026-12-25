"""AutoRec: Autoencoders Meet Collaborative Filtering (Sedhain et al., WWW 2015)."""

from __future__ import annotations

from typing import Literal, Sequence

import tensorflow as tf


class AutoRec(tf.keras.Model):
    """Masked collaborative filtering autoencoder supporting I-AutoRec and U-AutoRec."""

    def __init__(
        self,
        num_features: int,
        mode: Literal["item", "user"] = "item",
        hidden_units: Sequence[int] = (256,),
        hidden_activation: str = "sigmoid",
        l2_reg: float = 1e-4,
        mean_value: float = 3.5,
        name: str | None = None,
    ) -> None:
        if mode not in ("item", "user"):
            raise ValueError(f"mode must be 'item' or 'user', got {mode}")
        if not hidden_units:
            raise ValueError("hidden_units must contain at least one layer width")
        super().__init__(name=name or f"{mode}_autorec")
        self.num_features = int(num_features)
        self.mode = mode
        self.hidden_units = tuple(int(u) for u in hidden_units)
        self.hidden_activation = hidden_activation
        self.l2_reg = float(l2_reg)
        self.mean_value = float(mean_value)

        reg = tf.keras.regularizers.L2(self.l2_reg) if self.l2_reg > 0.0 else None

        self.encoder_layers = [
            tf.keras.layers.Dense(
                units=u,
                activation=self.hidden_activation,
                kernel_regularizer=reg,
                name=f"enc_dense_{idx}",
            )
            for idx, u in enumerate(self.hidden_units)
        ]
        # Mirror hidden layers (excluding bottleneck) in decoder before linear reconstruction.
        self.decoder_hidden_layers = [
            tf.keras.layers.Dense(
                units=u,
                activation=self.hidden_activation,
                kernel_regularizer=reg,
                name=f"dec_dense_{idx}",
            )
            for idx, u in enumerate(reversed(self.hidden_units[:-1]))
        ]
        self.output_layer = tf.keras.layers.Dense(
            units=self.num_features,
            activation=None,
            kernel_regularizer=reg,
            name="reconstruction_out",
        )

    def call(
        self,
        inputs: tf.Tensor | tuple[tf.Tensor, tf.Tensor],
        training: bool = False,
    ) -> tf.Tensor:
        """Forward pass given either pre-centered x or (ratings, mask) tuple."""
        if isinstance(inputs, (tuple, list)) and len(inputs) == 2:
            ratings, mask = inputs
            r = tf.cast(ratings, tf.float32)
            m = tf.cast(mask, tf.float32)
            # Zero out unobserved entries after centering so missing entries contribute 0.
            h = m * (r - self.mean_value)
        else:
            h = tf.cast(inputs, tf.float32)

        for layer in self.encoder_layers:
            h = layer(h, training=training)
        for layer in self.decoder_hidden_layers:
            h = layer(h, training=training)
        return self.output_layer(h, training=training) + self.mean_value

    def predict_ratings(
        self,
        ratings: tf.Tensor,
        mask: tf.Tensor,
        clip_min: float = 1.0,
        clip_max: float = 5.0,
    ) -> tf.Tensor:
        """Reconstruct dense ratings clipped to the valid star scale."""
        preds = self((ratings, mask), training=False)
        return tf.clip_by_value(preds, clip_min, clip_max)

    def compute_loss_components(
        self,
        r_in: tf.Tensor,
        mask_in: tf.Tensor,
        r_target: tf.Tensor,
        mask_target: tf.Tensor,
        training: bool = True,
    ) -> tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Return (total_loss, masked_mse, reg_loss) with active Keras L2 penalties."""
        preds = self((r_in, mask_in), training=training)
        r_t = tf.cast(r_target, tf.float32)
        m_t = tf.cast(mask_target, tf.float32)
        denom = tf.maximum(tf.reduce_sum(m_t), 1.0)
        mse = tf.reduce_sum(tf.square(preds - r_t) * m_t) / denom
        reg_loss = tf.add_n(self.losses) if self.losses else tf.constant(0.0, dtype=tf.float32)
        total = mse + reg_loss
        return total, mse, reg_loss
