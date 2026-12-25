"""Shape, gradient, masking, and mathematical identity tests for all six models."""

import numpy as np
import pytest
import tensorflow as tf

from recsys.data import build_ctr_sequence_splits, make_synthetic_movielens
from recsys.models import (
    AUGRULayer,
    AutoRec,
    DIEN,
    DIN,
    DeepAndCross,
    Dice,
    PNN,
    WideAndDeep,
)


def _sample_ctr_batch(seed: int = 21, batch_size: int = 8):
    ds = make_synthetic_movielens(num_users=25, num_items=30, num_interactions=600, seed=seed)
    splits = build_ctr_sequence_splits(
        ds, max_seq_len=8, neg_ratio=1, num_ranking_negatives=9, seed=seed
    )
    batch = {k: tf.convert_to_tensor(v[:batch_size]) for k, v in splits.train.items()}
    labels = tf.convert_to_tensor(splits.train_y[:batch_size], dtype=tf.float32)
    return ds.vocab_sizes, batch, labels


def _assert_all_grads_finite_and_present(grads, variables):
    assert len(grads) == len(variables)
    for g, v in zip(grads, variables):
        assert g is not None, f"Missing gradient for {v.name}"
        assert bool(tf.reduce_all(tf.math.is_finite(g)).numpy()), f"Non-finite gradient for {v.name}"


@pytest.mark.parametrize("mode", ["item", "user"])
def test_autorec_modes_and_active_l2_loss(mode):
    rng = np.random.default_rng(0)
    ratings = tf.constant(rng.uniform(1.0, 5.0, size=(6, 10)).astype(np.float32))
    mask = tf.constant((rng.random((6, 10)) > 0.4).astype(np.float32))

    m_no_reg = AutoRec(num_features=10, mode=mode, hidden_units=(8,), l2_reg=0.0)
    m_reg = AutoRec(num_features=10, mode=mode, hidden_units=(8,), l2_reg=1e-2)

    _ = m_no_reg((ratings, mask), training=False)
    _ = m_reg((ratings, mask), training=False)
    m_reg.set_weights(m_no_reg.get_weights())

    tot_0, mse_0, reg_0 = m_no_reg.compute_loss_components(ratings, mask, ratings, mask)
    tot_r, mse_r, reg_r = m_reg.compute_loss_components(ratings, mask, ratings, mask)

    assert np.isclose(mse_0.numpy(), mse_r.numpy(), atol=1e-6)
    assert float(reg_0.numpy()) == 0.0
    assert float(reg_r.numpy()) > 0.0
    assert float(tot_r.numpy()) > float(tot_0.numpy())

    with tf.GradientTape() as tape:
        tot, _, _ = m_reg.compute_loss_components(ratings, mask, ratings, mask, training=True)
    grads = tape.gradient(tot, m_reg.trainable_variables)
    _assert_all_grads_finite_and_present(grads, m_reg.trainable_variables)


@pytest.mark.parametrize("task", ["ctr", "rating"])
def test_wide_and_deep_shapes_grads_and_matrix(task):
    vocab, batch, labels = _sample_ctr_batch()
    model = WideAndDeep(vocab_sizes=vocab, task=task, embed_dim=8, deep_units=(16, 8))
    with tf.GradientTape() as tape:
        out = model(batch, training=True)
        target = labels if task == "ctr" else 1.0 + 4.0 * labels
        loss = tf.reduce_mean(tf.square(tf.squeeze(out, -1) - target))
    assert out.shape == (8, 1)
    if task == "rating":
        assert float(tf.reduce_min(out).numpy()) >= 1.0
        assert float(tf.reduce_max(out).numpy()) <= 5.0
    grads = tape.gradient(loss, model.trainable_variables)
    assert any(g is not None and float(tf.reduce_sum(tf.abs(g)).numpy()) > 0 for g in grads)
    mat = model.extract_field_interaction_matrix()
    assert mat.shape == (6, 6)
    np.testing.assert_allclose(mat, mat.T)


@pytest.mark.parametrize("product_type", ["inner", "outer", "both"])
def test_pnn_variants_and_pairwise_matrix(product_type):
    vocab, batch, labels = _sample_ctr_batch()
    model = PNN(vocab_sizes=vocab, product_type=product_type, embed_dim=6, mlp_units=(16, 8))
    with tf.GradientTape() as tape:
        logits = tf.squeeze(model.compute_logits(batch, training=True), axis=-1)
        loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits))
    grads = tape.gradient(loss, model.trainable_variables)
    _assert_all_grads_finite_and_present(grads, model.trainable_variables)
    mat = model.compute_pairwise_strength(batch)
    assert mat.shape == (6, 6)
    np.testing.assert_allclose(mat, mat.T)


@pytest.mark.parametrize("cross_mode", ["matrix", "vector"])
def test_dcn_modes_and_cross_matrix(cross_mode):
    vocab, batch, labels = _sample_ctr_batch()
    model = DeepAndCross(
        vocab_sizes=vocab, embed_dim=6, num_cross_layers=2, cross_mode=cross_mode, deep_units=(16, 8)
    )
    with tf.GradientTape() as tape:
        logits = tf.squeeze(model.compute_logits(batch, training=True), axis=-1)
        loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits))
    grads = tape.gradient(loss, model.trainable_variables)
    _assert_all_grads_finite_and_present(grads, model.trainable_variables)
    mat = model.extract_cross_field_matrix()
    assert mat.shape == (6, 6)
    np.testing.assert_allclose(mat, mat.T)


def test_dice_and_din_mask_invariance():
    dice = Dice()
    x = tf.constant([[1.0, -2.0, 0.5], [-1.0, 2.0, -0.5]], dtype=tf.float32)
    y_train = dice(x, training=True)
    y_eval = dice(x, training=False)
    assert y_train.shape == x.shape
    assert y_eval.shape == x.shape

    vocab, batch, labels = _sample_ctr_batch()
    model = DIN(vocab_sizes=vocab, embed_dim=8, att_hidden=16, mlp_units=(16, 8))
    with tf.GradientTape() as tape:
        logits = tf.squeeze(model.compute_logits(batch, training=True), axis=-1)
        loss = tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=logits))
    grads = tape.gradient(loss, model.trainable_variables)
    _assert_all_grads_finite_and_present(grads, model.trainable_variables)

    # Changing padded history IDs (where hist_mask == 0) must not alter output or valid weights.
    p1, att1 = model.predict_with_attention(batch)
    batch_mut = dict(batch)
    mask_np = batch["hist_mask"].numpy()
    h_it_mut = batch["hist_item_ids"].numpy().copy()
    h_ge_mut = batch["hist_genre_ids"].numpy().copy()
    h_it_mut[mask_np == 0.0] = 5
    h_ge_mut[mask_np == 0.0] = 2
    batch_mut["hist_item_ids"] = tf.convert_to_tensor(h_it_mut)
    batch_mut["hist_genre_ids"] = tf.convert_to_tensor(h_ge_mut)

    p2, att2 = model.predict_with_attention(batch_mut)
    np.testing.assert_allclose(p1.numpy(), p2.numpy(), atol=1e-6)
    np.testing.assert_allclose(att1.numpy(), att2.numpy(), atol=1e-6)
    assert np.all(att1.numpy()[mask_np == 0.0] == 0.0)


def test_augru_mathematical_identities_and_dien_grads():
    rng = np.random.default_rng(3)
    h_seq = tf.constant(rng.normal(size=(4, 5, 6)).astype(np.float32))
    layer = AUGRULayer(units=6)

    # Identity 1: zero attention freezes state at initial zeros.
    zero_att = tf.zeros((4, 5), dtype=tf.float32)
    state_zero, gates_zero = layer(h_seq, zero_att)
    np.testing.assert_allclose(state_zero.numpy(), 0.0, atol=1e-7)
    np.testing.assert_allclose(gates_zero.numpy(), 0.0, atol=1e-7)

    # Identity 2: unit attention reproduces exact manual standard GRU recurrence.
    one_att = tf.ones((4, 5), dtype=tf.float32)
    state_one, _ = layer(h_seq, one_att)
    s = np.zeros((4, 6), dtype=np.float32)
    h_np = h_seq.numpy()
    sig = lambda z: 1.0 / (1.0 + np.exp(-z))
    for t in range(5):
        xt = h_np[:, t, :]
        rt = sig(xt @ layer.kernel_r.numpy() + s @ layer.recurrent_r.numpy() + layer.bias_r.numpy())
        ut = sig(xt @ layer.kernel_u.numpy() + s @ layer.recurrent_u.numpy() + layer.bias_u.numpy())
        ct = np.tanh(
            xt @ layer.kernel_h.numpy() + (rt * s) @ layer.recurrent_h.numpy() + layer.bias_h.numpy()
        )
        s = (1.0 - ut) * s + ut * ct
    np.testing.assert_allclose(state_one.numpy(), s, atol=1e-5)

    # Full DIEN gradient & cold-start mask safety check.
    vocab, batch, labels = _sample_ctr_batch()
    model = DIEN(vocab_sizes=vocab, embed_dim=6, mlp_units=(16, 8), aux_loss_weight=0.2)
    with tf.GradientTape() as tape:
        logits, aux_loss = model.compute_logits_and_aux(batch, training=True)
        bce = tf.reduce_mean(
            tf.nn.sigmoid_cross_entropy_with_logits(labels=labels, logits=tf.squeeze(logits, -1))
        )
        total = bce + model.aux_loss_weight * aux_loss
    assert float(aux_loss.numpy()) > 0.0
    grads = tape.gradient(total, model.trainable_variables)
    _assert_all_grads_finite_and_present(grads, model.trainable_variables)

    cold_batch = dict(batch)
    cold_batch["hist_mask"] = tf.zeros_like(batch["hist_mask"])
    cold_p, cold_att, cold_gates = model.predict_with_evolution(cold_batch)
    assert bool(tf.reduce_all(tf.math.is_finite(cold_p)).numpy())
    np.testing.assert_allclose(cold_att.numpy(), 0.0, atol=1e-7)
    np.testing.assert_allclose(cold_gates.numpy(), 0.0, atol=1e-7)
