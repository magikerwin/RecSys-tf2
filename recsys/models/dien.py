"""Deep Interest Evolution Network (Zhou et al., AAAI 2019) with AUGRU & Aux Loss."""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import tensorflow as tf

from recsys.models.din import Dice


class AUGRULayer(tf.keras.layers.Layer):
    """Attentional Update-Gate GRU (AUGRU) evolving user interest toward a target item.

    Equations at step t with hidden interest h_t, attention scalar a_t, prev state s_{t-1}:
      r_t  = sigmoid(W_r h_t + U_r s_{t-1} + b_r)
      u_t  = sigmoid(W_u h_t + U_u s_{t-1} + b_u)
      u'_t = a_t * u_t
      c_t  = tanh(W_h h_t + U_h (r_t * s_{t-1}) + b_h)
      s_t  = (1 - u'_t) * s_{t-1} + u'_t * c_t
    """

    def __init__(self, units: int, name: str = "augru_layer") -> None:
        super().__init__(name=name)
        self.supports_masking = True
        self.units = int(units)
        self.kernel_r = None
        self.recurrent_r = None
        self.bias_r = None
        self.kernel_u = None
        self.recurrent_u = None
        self.bias_u = None
        self.kernel_h = None
        self.recurrent_h = None
        self.bias_h = None

    def build(self, input_shape) -> None:
        in_dim = int(input_shape[-1])
        u = self.units
        self.kernel_r = self.add_weight(
            name="W_r", shape=(in_dim, u), initializer="glorot_uniform", trainable=True
        )
        self.recurrent_r = self.add_weight(
            name="U_r", shape=(u, u), initializer="orthogonal", trainable=True
        )
        self.bias_r = self.add_weight(name="b_r", shape=(u,), initializer="zeros", trainable=True)

        self.kernel_u = self.add_weight(
            name="W_u", shape=(in_dim, u), initializer="glorot_uniform", trainable=True
        )
        self.recurrent_u = self.add_weight(
            name="U_u", shape=(u, u), initializer="orthogonal", trainable=True
        )
        self.bias_u = self.add_weight(name="b_u", shape=(u,), initializer="zeros", trainable=True)

        self.kernel_h = self.add_weight(
            name="W_h", shape=(in_dim, u), initializer="glorot_uniform", trainable=True
        )
        self.recurrent_h = self.add_weight(
            name="U_h", shape=(u, u), initializer="orthogonal", trainable=True
        )
        self.bias_h = self.add_weight(name="b_h", shape=(u,), initializer="zeros", trainable=True)
        super().build(input_shape)

    def call(
        self,
        h_seq: tf.Tensor,
        att_scores: tf.Tensor,
        mask: tf.Tensor | None = None,
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        """Run AUGRU over left-aligned sequence.

        Returns:
          final_state: (B, units)
          gate_norms: (B, L) mean effective update gate magnitude per step.
        """
        batch_size = tf.shape(h_seq)[0]
        seq_len = tf.shape(h_seq)[1]
        a_seq = tf.cast(att_scores, tf.float32)
        if mask is not None:
            a_seq = a_seq * tf.cast(mask, tf.float32)

        h_ta = tf.TensorArray(dtype=tf.float32, size=seq_len)
        h_ta = h_ta.unstack(tf.transpose(h_seq, [1, 0, 2]))
        a_ta = tf.TensorArray(dtype=tf.float32, size=seq_len)
        a_ta = a_ta.unstack(tf.transpose(a_seq, [1, 0]))
        gate_ta = tf.TensorArray(dtype=tf.float32, size=seq_len)

        init_state = tf.zeros([batch_size, self.units], dtype=tf.float32)

        def cond(t, state, g_ta):
            return t < seq_len

        def body(t, state, g_ta):
            xt = h_ta.read(t)  # (B, in_dim)
            at = tf.expand_dims(a_ta.read(t), axis=-1)  # (B, 1)

            r_t = tf.nn.sigmoid(
                tf.matmul(xt, self.kernel_r) + tf.matmul(state, self.recurrent_r) + self.bias_r
            )
            u_t = tf.nn.sigmoid(
                tf.matmul(xt, self.kernel_u) + tf.matmul(state, self.recurrent_u) + self.bias_u
            )
            u_prime = at * u_t
            c_t = tf.nn.tanh(
                tf.matmul(xt, self.kernel_h)
                + tf.matmul(r_t * state, self.recurrent_h)
                + self.bias_h
            )
            new_state = (1.0 - u_prime) * state + u_prime * c_t
            g_ta = g_ta.write(t, tf.reduce_mean(u_prime, axis=-1))
            return t + 1, new_state, g_ta

        _, final_state, gate_ta = tf.while_loop(cond, body, [tf.constant(0), init_state, gate_ta])
        gate_norms = tf.transpose(gate_ta.stack(), [1, 0])  # (B, L)
        return final_state, gate_norms


class DIEN(tf.keras.Model):
    """Deep Interest Evolution Network: GRU extractor + aux loss + bilinear att + AUGRU."""

    def __init__(
        self,
        vocab_sizes: Dict[str, int],
        embed_dim: int = 16,
        mlp_units: Sequence[int] = (64, 32),
        aux_loss_weight: float = 0.2,
        name: str = "dien",
    ) -> None:
        super().__init__(name=name)
        self.vocab_sizes = {k: int(v) for k, v in vocab_sizes.items()}
        self.embed_dim = int(embed_dim)
        self.seq_dim = self.embed_dim * 2  # concat(item_emb, genre_emb)
        self.mlp_units = tuple(int(u) for u in mlp_units)
        self.aux_loss_weight = float(aux_loss_weight)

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

        # Interest Extractor GRU.
        self.interest_gru = tf.keras.layers.GRU(
            units=self.seq_dim,
            return_sequences=True,
            name="interest_extractor_gru",
        )

        # Auxiliary next-click classifier supervising intermediate GRU states.
        self.aux_fc1 = tf.keras.layers.Dense(units=32, activation="sigmoid", name="aux_fc1")
        self.aux_fc2 = tf.keras.layers.Dense(units=1, activation=None, name="aux_fc2")

        # Bilinear target attention matrix W_att.
        self.att_weight = self.add_weight(
            name="bilinear_W_att",
            shape=(self.seq_dim, self.seq_dim),
            initializer="glorot_uniform",
            trainable=True,
        )

        # Interest Evolution AUGRU.
        self.augru = AUGRULayer(units=self.seq_dim, name="interest_evolution_augru")

        self.mlp_dense = []
        self.mlp_dice = []
        for idx, units in enumerate(self.mlp_units):
            self.mlp_dense.append(
                tf.keras.layers.Dense(units=units, activation=None, name=f"mlp_fc_{idx}")
            )
            self.mlp_dice.append(Dice(name=f"mlp_dice_{idx}"))
        self.out_layer = tf.keras.layers.Dense(units=1, activation=None, name="logit")

    def compute_auxiliary_loss(
        self,
        h_seq: tf.Tensor,
        pos_next_emb: tf.Tensor,
        neg_next_emb: tf.Tensor,
        valid_next_mask: tf.Tensor,
    ) -> tf.Tensor:
        """Compute auxiliary next-click binary cross-entropy across valid transitions."""
        h_prev = h_seq[:, :-1, :]  # (B, L-1, 2D)
        pos_target = pos_next_emb[:, 1:, :]
        neg_target = neg_next_emb[:, 1:, :]
        m = tf.cast(valid_next_mask, tf.float32)  # (B, L-1)

        pos_in = tf.concat([h_prev, pos_target], axis=-1)
        neg_in = tf.concat([h_prev, neg_target], axis=-1)

        pos_logit = tf.squeeze(self.aux_fc2(self.aux_fc1(pos_in)), axis=-1)
        neg_logit = tf.squeeze(self.aux_fc2(self.aux_fc1(neg_in)), axis=-1)

        pos_bce = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=tf.ones_like(pos_logit), logits=pos_logit
        )
        neg_bce = tf.nn.sigmoid_cross_entropy_with_logits(
            labels=tf.zeros_like(neg_logit), logits=neg_logit
        )
        denom = tf.maximum(tf.reduce_sum(m), 1.0)
        return tf.reduce_sum((pos_bce + neg_bce) * 0.5 * m) / denom

    def _compute_bilinear_attention(
        self,
        h_seq: tf.Tensor,
        query: tf.Tensor,
        hist_mask: tf.Tensor,
    ) -> tf.Tensor:
        # score_t = (h_t @ W_att) · q
        proj = tf.matmul(h_seq, self.att_weight)  # (B, L, 2D)
        raw_scores = tf.reduce_sum(proj * tf.expand_dims(query, axis=1), axis=-1)  # (B, L)
        m = tf.cast(hist_mask, tf.float32)
        paddings = tf.ones_like(raw_scores) * (-1e9)
        masked_scores = tf.where(m > 0.5, raw_scores, paddings)
        # Guard cold-start rows where all mask entries are 0.
        att = tf.nn.softmax(masked_scores, axis=-1) * m
        denom = tf.reduce_sum(att, axis=-1, keepdims=True)
        return tf.where(denom > 0.0, att / tf.maximum(denom, 1e-12), tf.zeros_like(att))

    def _forward_internal(
        self,
        inputs: Dict[str, tf.Tensor],
        training: bool = False,
        return_aux: bool = False,
    ):
        target_item = self.item_emb(tf.cast(inputs["item_id"], tf.int32))
        target_genre = self.genre_emb(tf.cast(inputs["genre_id"], tf.int32))
        query = tf.concat([target_item, target_genre], axis=-1)

        hist_item = self.item_emb(tf.cast(inputs["hist_item_ids"], tf.int32))
        hist_genre = self.genre_emb(tf.cast(inputs["hist_genre_ids"], tf.int32))
        keys = tf.concat([hist_item, hist_genre], axis=-1)
        hist_mask = tf.cast(inputs["hist_mask"], tf.float32)

        h_seq = self.interest_gru(keys, training=training)
        h_seq = h_seq * tf.expand_dims(hist_mask, axis=-1)

        att_weights = self._compute_bilinear_attention(h_seq, query, hist_mask)
        evolved_state, gate_norms = self.augru(h_seq, att_weights, mask=hist_mask)

        user_vec = self.user_emb(tf.cast(inputs["user_id"], tf.int32))
        gender_vec = self.gender_emb(tf.cast(inputs["gender_id"], tf.int32))
        age_vec = self.age_emb(tf.cast(inputs["age_id"], tf.int32))
        occ_vec = self.occ_emb(tf.cast(inputs["occupation_id"], tf.int32))
        year = tf.reshape(tf.cast(inputs["release_year"], tf.float32), [-1, 1])

        h = tf.concat(
            [evolved_state, query, user_vec, gender_vec, age_vec, occ_vec, year],
            axis=-1,
        )
        for dense_layer, dice_layer in zip(self.mlp_dense, self.mlp_dice):
            h = dense_layer(h)
            h = dice_layer(h, training=training)
        logits = self.out_layer(h)

        if return_aux:
            neg_item = self.item_emb(tf.cast(inputs["neg_hist_item_ids"], tf.int32))
            neg_genre = self.genre_emb(tf.cast(inputs["neg_hist_genre_ids"], tf.int32))
            neg_keys = tf.concat([neg_item, neg_genre], axis=-1)
            valid_next_mask = hist_mask[:, :-1] * hist_mask[:, 1:]
            aux_loss = self.compute_auxiliary_loss(h_seq, keys, neg_keys, valid_next_mask)
            return logits, aux_loss, att_weights, gate_norms

        return logits, att_weights, gate_norms

    def compute_logits(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        logits, _, _ = self._forward_internal(inputs, training=training, return_aux=False)
        return logits

    def compute_logits_and_aux(
        self, inputs: Dict[str, tf.Tensor], training: bool = True
    ) -> Tuple[tf.Tensor, tf.Tensor]:
        logits, aux_loss, _, _ = self._forward_internal(
            inputs, training=training, return_aux=True
        )
        return logits, aux_loss

    def call(self, inputs: Dict[str, tf.Tensor], training: bool = False) -> tf.Tensor:
        return tf.nn.sigmoid(self.compute_logits(inputs, training=training))

    def predict_with_evolution(
        self, inputs: Dict[str, tf.Tensor]
    ) -> Tuple[tf.Tensor, tf.Tensor, tf.Tensor]:
        """Return (probabilities, attention_weights, gate_norms) with training=False."""
        logits, att_weights, gate_norms = self._forward_internal(
            inputs, training=False, return_aux=False
        )
        return tf.nn.sigmoid(logits), att_weights, gate_norms
