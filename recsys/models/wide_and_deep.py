"""Wide & Deep Learning for Recommender Systems (Cheng et al., DLRS 2016)."""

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

WIDE_CROSS_PAIRS = (
    ("user_id", "genre_id"),
    ("age_id", "genre_id"),
    ("occupation_id", "genre_id"),
    ("gender_id", "genre_id"),
)


class WideAndDeep(tf.keras.Model):
    """Jointly trained wide linear + crossed-feature model and deep embedding MLP."""

    def __init__(
        self,
        vocab_sizes: Dict[str, int],
        task: Literal["ctr", "rating"] = "ctr",
        embed_dim: int = 16,
        deep_units: Sequence[int] = (64, 32),
        dropout_rate: float = 0.1,
        name: str = "wide_and_deep",
    ) -> None:
        if task not in ("ctr", "rating"):
            raise ValueError(f"task must be 'ctr' or 'rating', got {task}")
        super().__init__(name=name)
        self.vocab_sizes = {k: int(v) for k, v in vocab_sizes.items()}
        self.task = task
        self.embed_dim = int(embed_dim)
        self.deep_units = tuple(int(u) for u in deep_units)
        self.dropout_rate = float(dropout_rate)

        # Wide branch: 1-D linear terms for sparse categorical fields.
        self.wide_embeddings = {
            field: tf.keras.layers.Embedding(
                input_dim=self.vocab_sizes[field],
                output_dim=1,
                embeddings_initializer="zeros",
                name=f"wide_{field}",
            )
            for field in CATEGORICAL_FIELDS
        }

        # Wide branch: explicit pairwise categorical cross terms (exact Cartesian index).
        self.cross_embeddings: Dict[str, tf.keras.layers.Embedding] = {}
        self.cross_vocab_b: Dict[str, int] = {}
        for f_a, f_b in WIDE_CROSS_PAIRS:
            key = f"{f_a}_x_{f_b}"
            v_a = self.vocab_sizes[f_a]
            v_b = self.vocab_sizes[f_b]
            self.cross_vocab_b[key] = v_b
            self.cross_embeddings[key] = tf.keras.layers.Embedding(
                input_dim=v_a * v_b,
                output_dim=1,
                embeddings_initializer="zeros",
                name=f"wide_cross_{key}",
            )

        self.wide_year_dense = tf.keras.layers.Dense(
            units=1,
            use_bias=False,
            kernel_initializer="zeros",
            name="wide_release_year",
        )
        self.global_bias = self.add_weight(
            name="global_bias",
            shape=(1,),
            initializer="zeros",
            trainable=True,
        )

        # Deep branch: dense embeddings + MLP.
        self.deep_embeddings = {
            field: tf.keras.layers.Embedding(
                input_dim=self.vocab_sizes[field],
                output_dim=self.embed_dim,
                name=f"deep_{field}",
            )
            for field in CATEGORICAL_FIELDS
        }
        self.deep_dense_layers = []
        self.deep_dropout_layers = []
        for idx, units in enumerate(self.deep_units):
            self.deep_dense_layers.append(
                tf.keras.layers.Dense(units=units, activation="relu", name=f"deep_dense_{idx}")
            )
            self.deep_dropout_layers.append(
                tf.keras.layers.Dropout(rate=self.dropout_rate, name=f"deep_drop_{idx}")
            )
        self.deep_out = tf.keras.layers.Dense(units=1, activation=None, name="deep_logit")

    def compute_logits(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        """Return raw scalar logits of shape (B, 1)."""
        # Wide linear sum.
        wide_parts = []
        for field in CATEGORICAL_FIELDS:
            ids = tf.cast(inputs[field], tf.int32)
            wide_parts.append(self.wide_embeddings[field](ids))
        for f_a, f_b in WIDE_CROSS_PAIRS:
            key = f"{f_a}_x_{f_b}"
            a = tf.cast(inputs[f_a], tf.int32)
            b = tf.cast(inputs[f_b], tf.int32)
            cross_idx = a * self.cross_vocab_b[key] + b
            wide_parts.append(self.cross_embeddings[key](cross_idx))

        year = tf.reshape(tf.cast(inputs["release_year"], tf.float32), [-1, 1])
        wide_logit = tf.add_n(wide_parts) + self.wide_year_dense(year) + self.global_bias

        # Deep MLP tower.
        deep_embs = [
            self.deep_embeddings[field](tf.cast(inputs[field], tf.int32))
            for field in CATEGORICAL_FIELDS
        ]
        deep_embs.append(year)
        h = tf.concat(deep_embs, axis=-1)
        for dense_layer, drop_layer in zip(self.deep_dense_layers, self.deep_dropout_layers):
            h = dense_layer(h)
            h = drop_layer(h, training=training)
        deep_logit = self.deep_out(h)
        return wide_logit + deep_logit

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        logits = self.compute_logits(inputs, training=training)
        if self.task == "ctr":
            return tf.nn.sigmoid(logits)
        return 1.0 + 4.0 * tf.nn.sigmoid(logits)

    def extract_field_interaction_matrix(self) -> np.ndarray:
        """Return a (6, 6) symmetric summary of wide linear & explicit cross magnitudes."""
        n = len(CATEGORICAL_FIELDS)
        field_to_idx = {f: i for i, f in enumerate(CATEGORICAL_FIELDS)}
        mat = np.zeros((n, n), dtype=np.float32)

        for field in CATEGORICAL_FIELDS:
            i = field_to_idx[field]
            w = self.wide_embeddings[field].get_weights()[0][1:]
            if w.size > 0:
                mat[i, i] = float(np.sqrt(np.mean(w ** 2)))

        for f_a, f_b in WIDE_CROSS_PAIRS:
            key = f"{f_a}_x_{f_b}"
            w = self.cross_embeddings[key].get_weights()[0]
            mag = float(np.sqrt(np.mean(w ** 2))) if w.size > 0 else 0.0
            i, j = field_to_idx[f_a], field_to_idx[f_b]
            mat[i, j] = mag
            mat[j, i] = mag

        return mat
