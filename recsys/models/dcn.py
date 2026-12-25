"""Deep & Cross Network (Wang et al., ADKDD 2017 / DCN-v2 WWW 2021)."""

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


class CrossNetwork(tf.keras.layers.Layer):
    """Explicit bounded-degree feature crossing network (DCN-v1 vector or DCN-v2 matrix)."""

    def __init__(
        self,
        num_layers: int = 3,
        cross_mode: Literal["matrix", "vector"] = "matrix",
        l2_reg: float = 1e-5,
        name: str = "cross_network",
    ) -> None:
        if cross_mode not in ("matrix", "vector"):
            raise ValueError(f"cross_mode must be 'matrix' or 'vector', got {cross_mode}")
        super().__init__(name=name)
        self.num_layers = int(num_layers)
        self.cross_mode = cross_mode
        self.l2_reg = float(l2_reg)
        self.kernels = []
        self.biases = []

    def build(self, input_shape) -> None:
        dim = int(input_shape[-1])
        reg = tf.keras.regularizers.L2(self.l2_reg) if self.l2_reg > 0.0 else None
        for idx in range(self.num_layers):
            if self.cross_mode == "matrix":
                k = self.add_weight(
                    name=f"W_{idx}",
                    shape=(dim, dim),
                    initializer="glorot_uniform",
                    regularizer=reg,
                    trainable=True,
                )
            else:
                k = self.add_weight(
                    name=f"w_{idx}",
                    shape=(dim,),
                    initializer="glorot_uniform",
                    regularizer=reg,
                    trainable=True,
                )
            b = self.add_weight(
                name=f"b_{idx}",
                shape=(dim,),
                initializer="zeros",
                trainable=True,
            )
            self.kernels.append(k)
            self.biases.append(b)
        super().build(input_shape)

    def call(self, x0: tf.Tensor) -> tf.Tensor:
        xl = x0
        for k, b in zip(self.kernels, self.biases):
            if self.cross_mode == "matrix":
                xw = tf.matmul(xl, k) + b
                xl = x0 * xw + xl
            else:
                # DCN-v1: x_{l+1} = x_0 * (x_l^T w_l) + b_l + x_l
                scalar = tf.tensordot(xl, k, axes=[[1], [0]])[:, tf.newaxis]
                xl = x0 * scalar + b + xl
        return xl


class DeepAndCross(tf.keras.Model):
    """Parallel Deep & Cross Network (DCN-v1 / DCN-v2) for CTR prediction."""

    def __init__(
        self,
        vocab_sizes: Dict[str, int],
        embed_dim: int = 16,
        num_cross_layers: int = 3,
        cross_mode: Literal["matrix", "vector"] = "matrix",
        deep_units: Sequence[int] = (64, 32),
        dropout_rate: float = 0.1,
        name: str = "dcn_v2",
    ) -> None:
        super().__init__(name=name)
        self.vocab_sizes = {k: int(v) for k, v in vocab_sizes.items()}
        self.embed_dim = int(embed_dim)
        self.num_cross_layers = int(num_cross_layers)
        self.cross_mode = cross_mode
        self.deep_units = tuple(int(u) for u in deep_units)
        self.dropout_rate = float(dropout_rate)

        self.embeddings = {
            field: tf.keras.layers.Embedding(
                input_dim=self.vocab_sizes[field],
                output_dim=self.embed_dim,
                name=f"emb_{field}",
            )
            for field in CATEGORICAL_FIELDS
        }
        self.cross_net = CrossNetwork(
            num_layers=self.num_cross_layers,
            cross_mode=self.cross_mode,
        )
        self.deep_layers = []
        self.drop_layers = []
        for idx, units in enumerate(self.deep_units):
            self.deep_layers.append(
                tf.keras.layers.Dense(units=units, activation="relu", name=f"deep_dense_{idx}")
            )
            self.drop_layers.append(
                tf.keras.layers.Dropout(rate=self.dropout_rate, name=f"deep_drop_{idx}")
            )
        self.out_layer = tf.keras.layers.Dense(units=1, activation=None, name="logit")

    def _build_x0(self, inputs: Dict[str, tf.Tensor]) -> tf.Tensor:
        embs = [
            self.embeddings[field](tf.cast(inputs[field], tf.int32))
            for field in CATEGORICAL_FIELDS
        ]
        year = tf.reshape(tf.cast(inputs["release_year"], tf.float32), [-1, 1])
        embs.append(year)
        return tf.concat(embs, axis=-1)

    def compute_logits(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        x0 = self._build_x0(inputs)
        cross_out = self.cross_net(x0)

        h = x0
        for dense_layer, drop_layer in zip(self.deep_layers, self.drop_layers):
            h = dense_layer(h)
            h = drop_layer(h, training=training)

        combined = tf.concat([cross_out, h], axis=-1)
        return self.out_layer(combined)

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        return tf.nn.sigmoid(self.compute_logits(inputs, training=training))

    def extract_cross_field_matrix(self) -> np.ndarray:
        """Aggregate sum_l |W_l| block Frobenius norms into a (6, 6) field matrix."""
        n = len(CATEGORICAL_FIELDS)
        d = self.embed_dim
        mat = np.zeros((n, n), dtype=np.float32)

        if self.cross_mode == "matrix":
            agg = np.zeros((n * d, n * d), dtype=np.float32)
            for k in self.cross_net.kernels:
                w = k.numpy()[: n * d, : n * d]
                agg += np.abs(w)
            for i in range(n):
                for j in range(n):
                    block = agg[i * d : (i + 1) * d, j * d : (j + 1) * d]
                    mat[i, j] = float(np.linalg.norm(block))
            # Symmetrize for clean pairwise interaction comparison.
            mat = 0.5 * (mat + mat.T)
        else:
            agg_vec = np.zeros(n * d, dtype=np.float32)
            for k in self.cross_net.kernels:
                agg_vec += np.abs(k.numpy()[: n * d])
            field_norms = np.array(
                [float(np.linalg.norm(agg_vec[i * d : (i + 1) * d])) for i in range(n)],
                dtype=np.float32,
            )
            mat = np.outer(field_norms, field_norms)

        return mat
