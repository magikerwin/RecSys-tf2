"""Deep Interest Network (Zhou et al., KDD 2018) with Dice and Local Activation."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import tensorflow as tf


class Dice(tf.keras.layers.Layer):
    """Data Adaptive Activation Function (DIN, Zhou et al. KDD 2018)."""

    def __init__(self, epsilon: float = 1e-8, name: str = "dice") -> None:
        super().__init__(name=name)
        self.epsilon = float(epsilon)
        self.bn = tf.keras.layers.BatchNormalization(
            center=False,
            scale=False,
            epsilon=self.epsilon,
            name="dice_bn",
        )
        self.alpha = None

    def build(self, input_shape) -> None:
        dim = int(input_shape[-1])
        self.alpha = self.add_weight(
            name="alpha",
            shape=(dim,),
            initializer="zeros",
            trainable=True,
        )
        super().build(input_shape)

    def call(self, inputs: tf.Tensor, training: bool = False) -> tf.Tensor:
        x_norm = self.bn(inputs, training=training)
        p = tf.nn.sigmoid(x_norm)
        return p * inputs + (1.0 - p) * self.alpha * inputs


class LocalActivationUnit(tf.keras.layers.Layer):
    """Target-aware attention unit over user behavior sequence."""

    def __init__(
        self,
        hidden_units: int = 32,
        use_softmax: bool = False,
        name: str = "local_activation_unit",
    ) -> None:
        super().__init__(name=name)
        self.hidden_units = int(hidden_units)
        self.use_softmax = bool(use_softmax)
        self.dense1 = tf.keras.layers.Dense(units=self.hidden_units, activation=None, name="att_fc1")
        self.dice1 = Dice(name="att_dice1")
        self.dense2 = tf.keras.layers.Dense(units=1, activation=None, name="att_fc2")

    def call(
        self,
        query: tf.Tensor,
        keys: tf.Tensor,
        mask: tf.Tensor,
        training: bool = False,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Compute pooled user interest vector (B, H) and attention weights (B, L)."""
        seq_len = tf.shape(keys)[1]
        q_tiled = tf.tile(tf.expand_dims(query, axis=1), [1, seq_len, 1])  # (B, L, H)
        att_input = tf.concat([keys, q_tiled, keys - q_tiled, keys * q_tiled], axis=-1)
        h = self.dense1(att_input)
        h = self.dice1(h, training=training)
        scores = tf.squeeze(self.dense2(h), axis=-1)  # (B, L)

        m = tf.cast(mask, tf.float32)
        if self.use_softmax:
            paddings = tf.ones_like(scores) * (-1e9)
            masked_scores = tf.where(m > 0.5, scores, paddings)
            weights = tf.nn.softmax(masked_scores, axis=-1) * m
        else:
            # Original DIN paper: unnormalized activation scores strictly zeroed on pad steps.
            weights = scores * m

        pooled = tf.reduce_sum(keys * tf.expand_dims(weights, axis=-1), axis=1)
        return pooled, weights


class DIN(tf.keras.Model):
    """Deep Interest Network with shared item/genre embeddings and Dice MLP."""

    def __init__(
        self,
        vocab_sizes: Dict[str, int],
        embed_dim: int = 16,
        att_hidden: int = 32,
        mlp_units: Sequence[int] = (64, 32),
        use_softmax_att: bool = False,
        name: str = "din",
    ) -> None:
        super().__init__(name=name)
        self.vocab_sizes = {k: int(v) for k, v in vocab_sizes.items()}
        self.embed_dim = int(embed_dim)
        self.att_hidden = int(att_hidden)
        self.mlp_units = tuple(int(u) for u in mlp_units)
        self.use_softmax_att = bool(use_softmax_att)

        self.item_emb = tf.keras.layers.Embedding(
            self.vocab_sizes["item_id"], self.embed_dim, name="emb_item_id"
        )
        self.genre_emb = tf.keras.layers.Embedding(
            self.vocab_sizes["genre_id"], self.embed_dim, name="emb_genre_id"
        )
        self.user_emb = tf.keras.layers.Embedding(
            self.vocab_sizes["user_id"], self.embed_dim, name="emb_user_id"
        )
        self.gender_emb = tf.keras.layers.Embedding(
            self.vocab_sizes["gender_id"], self.embed_dim, name="emb_gender_id"
        )
        self.age_emb = tf.keras.layers.Embedding(
            self.vocab_sizes["age_id"], self.embed_dim, name="emb_age_id"
        )
        self.occ_emb = tf.keras.layers.Embedding(
            self.vocab_sizes["occupation_id"], self.embed_dim, name="emb_occupation_id"
        )

        self.attention = LocalActivationUnit(
            hidden_units=self.att_hidden,
            use_softmax=self.use_softmax_att,
        )
        self.mlp_dense = []
        self.mlp_dice = []
        for idx, units in enumerate(self.mlp_units):
            self.mlp_dense.append(
                tf.keras.layers.Dense(units=units, activation=None, name=f"mlp_fc_{idx}")
            )
            self.mlp_dice.append(Dice(name=f"mlp_dice_{idx}"))
        self.out_layer = tf.keras.layers.Dense(units=1, activation=None, name="logit")

    def _forward_internal(
        self,
        inputs: Dict[str, tf.Tensor],
        training: bool = False,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        target_item = self.item_emb(tf.cast(inputs["item_id"], tf.int32))
        target_genre = self.genre_emb(tf.cast(inputs["genre_id"], tf.int32))
        query = tf.concat([target_item, target_genre], axis=-1)  # (B, 2D)

        hist_item = self.item_emb(tf.cast(inputs["hist_item_ids"], tf.int32))
        hist_genre = self.genre_emb(tf.cast(inputs["hist_genre_ids"], tf.int32))
        keys = tf.concat([hist_item, hist_genre], axis=-1)  # (B, L, 2D)
        hist_mask = tf.cast(inputs["hist_mask"], tf.float32)

        pooled_interest, att_weights = self.attention(query, keys, hist_mask, training=training)

        user_vec = self.user_emb(tf.cast(inputs["user_id"], tf.int32))
        gender_vec = self.gender_emb(tf.cast(inputs["gender_id"], tf.int32))
        age_vec = self.age_emb(tf.cast(inputs["age_id"], tf.int32))
        occ_vec = self.occ_emb(tf.cast(inputs["occupation_id"], tf.int32))
        year = tf.reshape(tf.cast(inputs["release_year"], tf.float32), [-1, 1])

        h = tf.concat(
            [pooled_interest, query, user_vec, gender_vec, age_vec, occ_vec, year],
            axis=-1,
        )
        for dense_layer, dice_layer in zip(self.mlp_dense, self.mlp_dice):
            h = dense_layer(h)
            h = dice_layer(h, training=training)
        logits = self.out_layer(h)
        return logits, att_weights

    def compute_logits(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        logits, _ = self._forward_internal(inputs, training=training)
        return logits

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        return tf.nn.sigmoid(self.compute_logits(inputs, training=training))

    def predict_with_attention(
        self,
        inputs: Dict[str, tf.Tensor],
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Return (probabilities, attention_weights) with training=False."""
        logits, att_weights = self._forward_internal(inputs, training=False)
        return tf.nn.sigmoid(logits), att_weights
