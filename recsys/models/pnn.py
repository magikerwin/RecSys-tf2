"""Product-based Neural Networks (Qu et al., ICDM 2016) — IPNN, OPNN, and PNN*."""

from __future__ import annotations

from typing import Dict, Literal, Sequence

import numpy as np
import tensorflow as tf

CATEGORICAL_FIELDS = (
    "user_id",
    "item_id",
    "genre_id",
    "gender_id",
    "age_id",
    "occupation_id",
)


class PNN(tf.keras.Model):
    """Inner / Outer Product-based Neural Network over uniform-dim field embeddings."""

    def __init__(
        self,
        vocab_sizes: Dict[str, int],
        product_type: Literal["inner", "outer", "both"] = "inner",
        embed_dim: int = 16,
        mlp_units: Sequence[int] = (64, 32),
        dropout_rate: float = 0.1,
        name: str = "pnn",
    ) -> None:
        if product_type not in ("inner", "outer", "both"):
            raise ValueError(
                f"product_type must be 'inner', 'outer', or 'both', got {product_type}"
            )
        super().__init__(name=name)
        self.vocab_sizes = {k: int(v) for k, v in vocab_sizes.items()}
        self.product_type = product_type
        self.embed_dim = int(embed_dim)
        self.mlp_units = tuple(int(u) for u in mlp_units)
        self.dropout_rate = float(dropout_rate)
        self.num_fields = len(CATEGORICAL_FIELDS)

        self.pair_i = []
        self.pair_j = []
        for i in range(self.num_fields):
            for j in range(i + 1, self.num_fields):
                self.pair_i.append(i)
                self.pair_j.append(j)
        self.num_pairs = len(self.pair_i)  # 15 for 6 fields

        self.embeddings = {
            field: tf.keras.layers.Embedding(
                input_dim=self.vocab_sizes[field],
                output_dim=self.embed_dim,
                name=f"emb_{field}",
            )
            for field in CATEGORICAL_FIELDS
        }

        if self.product_type in ("outer", "both"):
            self.outer_kernel = self.add_weight(
                name="outer_product_kernel",
                shape=(self.num_pairs, self.embed_dim, self.embed_dim),
                initializer="glorot_uniform",
                trainable=True,
            )
        else:
            self.outer_kernel = None

        self.dense_layers = []
        self.drop_layers = []
        for idx, units in enumerate(self.mlp_units):
            self.dense_layers.append(
                tf.keras.layers.Dense(units=units, activation="relu", name=f"mlp_{idx}")
            )
            self.drop_layers.append(
                tf.keras.layers.Dropout(rate=self.dropout_rate, name=f"drop_{idx}")
            )
        self.out_layer = tf.keras.layers.Dense(units=1, activation=None, name="logit")

    def _embed_stack(self, inputs: Dict[str, tf.Tensor]) -> tf.Tensor:
        embs = [
            self.embeddings[field](tf.cast(inputs[field], tf.int32))
            for field in CATEGORICAL_FIELDS
        ]
        return tf.stack(embs, axis=1)  # (B, F, D)

    def compute_logits(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        stacked = self._embed_stack(inputs)  # (B, F, D)
        batch_size = tf.shape(stacked)[0]
        linear_part = tf.reshape(stacked, [batch_size, self.num_fields * self.embed_dim])

        e_i = tf.gather(stacked, self.pair_i, axis=1)  # (B, P, D)
        e_j = tf.gather(stacked, self.pair_j, axis=1)  # (B, P, D)

        parts = [linear_part]
        if self.product_type in ("inner", "both"):
            inner_prod = tf.reduce_sum(e_i * e_j, axis=-1)  # (B, P)
            parts.append(inner_prod)

        if self.product_type in ("outer", "both"):
            # Bilinear kernel contraction per pair: sum_{u,v} e_i[u] * K[p, u, v] * e_j[v].
            outer_prod = tf.einsum("bpu,puv,bpv->bp", e_i, self.outer_kernel, e_j)
            parts.append(outer_prod)

        year = tf.reshape(tf.cast(inputs["release_year"], tf.float32), [-1, 1])
        parts.append(year)

        h = tf.concat(parts, axis=-1)
        for dense_layer, drop_layer in zip(self.dense_layers, self.drop_layers):
            h = dense_layer(h)
            h = drop_layer(h, training=training)
        return self.out_layer(h)

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        return tf.nn.sigmoid(self.compute_logits(inputs, training=training))

    def compute_pairwise_strength(self, batch: Dict[str, tf.Tensor]) -> np.ndarray:
        """Compute (6, 6) mean |<e_i, e_j>| inner-product strength matrix over a batch."""
        stacked = self._embed_stack(batch).numpy()  # (B, F, D)
        n = self.num_fields
        mat = np.zeros((n, n), dtype=np.float32)
        for i in range(n):
            for j in range(i, n):
                dots = np.sum(stacked[:, i, :] * stacked[:, j, :], axis=-1)
                val = float(np.mean(np.abs(dots)))
                mat[i, j] = val
                mat[j, i] = val
        return mat
