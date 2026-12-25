"""Unified training, evaluation, benchmarking, and Studio web-artifact exporter."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import tensorflow as tf

from recsys.data import (
    AutoRecSplits,
    CTRSequenceSplits,
    RatingRegressionSplits,
    RecSysDataset,
    build_autorec_splits,
    build_ctr_sequence_splits,
    build_rating_regression_splits,
    load_movielens,
    make_synthetic_movielens,
)
from recsys.metrics import (
    binary_logloss,
    compute_target_ranks,
    hit_rate_at_k,
    mae,
    ndcg_at_k,
    rmse,
    roc_auc,
)
from recsys.models import AUGRULayer, AutoRec, DIEN, DIN, DeepAndCross, PNN, WideAndDeep

FIELD_DISPLAY_NAMES = ["User", "Movie", "Genre", "Gender", "Age", "Occupation"]

# Curated recognizable MovieLens-100K titles spanning 8 distinct genres (matched by substring).
CURATED_TITLE_PREFIXES = [
    # Sci-Fi
    "Star Wars (1977)",
    "Empire Strikes Back",
    "Return of the Jedi",
    "Blade Runner",
    "Terminator 2",
    "Terminator, The",
    "Back to the Future",
    "2001: A Space Odyssey",
    "E.T. the Extra-Terrestrial",
    "Jurassic Park",
    # Animation / Children
    "Toy Story",
    "Lion King",
    "Aladdin (1992)",
    "Beauty and the Beast",
    "Wallace & Gromit",
    "Wrong Trousers",
    "Babe (1995)",
    "Wizard of Oz",
    # Crime / Noir
    "Godfather, The (1972)",
    "Godfather: Part II",
    "Pulp Fiction",
    "GoodFellas",
    "Usual Suspects",
    "Fargo (1996)",
    "Chinatown (1974)",
    "Reservoir Dogs",
    # Drama
    "Shawshank Redemption",
    "Schindler's List",
    "Forrest Gump",
    "One Flew Over",
    "Citizen Kane",
    "Dead Poets Society",
    "Apocalypse Now",
    "Amadeus (1984)",
    # Romance / Comedy
    "Casablanca (1942)",
    "Titanic (1997)",
    "Sleepless in Seattle",
    "When Harry Met Sally",
    "Princess Bride",
    "Groundhog Day",
    "Annie Hall",
    "Monty Python and the Holy Grail",
    # Horror / Thriller
    "Alien (1979)",
    "Aliens (1986)",
    "Silence of the Lambs",
    "Psycho (1960)",
    "Shining, The",
    "Seven (Se7en)",
    "Jaws (1975)",
    "Vertigo (1958)",
    # Action / Adventure
    "Raiders of the Lost Ark",
    "Indiana Jones and the Last Crusade",
    "Die Hard (1988)",
    "Heat (1995)",
    "Braveheart (1995)",
    "Fugitive, The (1993)",
    "Mission: Impossible",
    "GoldenEye (1995)",
    "Top Gun (1986)",
    "Speed (1994)",
]


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)


def _round_nested(obj: Any, decimals: int = 4) -> Any:
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        if not math.isfinite(v):
            return 0.0
        return round(v, decimals)
    if isinstance(obj, (np.integer, int)):
        return int(obj)
    if isinstance(obj, np.ndarray):
        return _round_nested(obj.tolist(), decimals=decimals)
    if isinstance(obj, list):
        return [_round_nested(x, decimals=decimals) for x in obj]
    if isinstance(obj, dict):
        return {k: _round_nested(v, decimals=decimals) for k, v in obj.items()}
    return obj


def _normalize_matrix(mat: np.ndarray) -> np.ndarray:
    m = np.asarray(mat, dtype=np.float32)
    peak = float(np.max(np.abs(m)))
    if peak <= 1e-12:
        return np.zeros_like(m)
    return m / peak


def _iter_dict_batches(
    features: Dict[str, np.ndarray],
    labels: Optional[np.ndarray],
    batch_size: int,
    shuffle: bool = False,
    rng: Optional[np.random.Generator] = None,
):
    n = next(iter(features.values())).shape[0]
    order = rng.permutation(n) if (shuffle and rng is not None) else np.arange(n)
    for start in range(0, n, batch_size):
        idx = order[start : start + batch_size]
        batch_x = {k: tf.convert_to_tensor(v[idx]) for k, v in features.items()}
        if labels is None:
            yield batch_x
        else:
            yield batch_x, tf.convert_to_tensor(labels[idx], dtype=tf.float32)


def _predict_in_batches(
    model: tf.keras.Model,
    features: Dict[str, np.ndarray],
    batch_size: int = 1024,
) -> Tuple[np.ndarray, float]:
    preds = []
    t0 = time.perf_counter()
    batches = 0
    for batch_x in _iter_dict_batches(features, None, batch_size=batch_size, shuffle=False):
        p = model(batch_x, training=False)
        preds.append(p.numpy().ravel())
        batches += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_batch = elapsed_ms / max(batches, 1)
    return np.concatenate(preds, axis=0) if preds else np.array([], dtype=np.float32), ms_per_batch


def train_autorec(
    splits: AutoRecSplits,
    epochs: int = 40,
    batch_size: int = 128,
    hidden_units: Tuple[int, ...] = (256,),
    lr: float = 1e-3,
    l2_reg: float = 1e-4,
    seed: int = 42,
) -> Tuple[AutoRec, Dict[str, Any]]:
    _set_seed(seed)
    rng = np.random.default_rng(seed)
    n_rows, n_cols = splits.train_matrix.shape

    model = AutoRec(
        num_features=n_cols,
        mode=splits.mode,
        hidden_units=hidden_units,
        hidden_activation="sigmoid",
        l2_reg=l2_reg,
        mean_value=splits.global_mean,
    )
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    # Warm build to count parameters cleanly.
    _ = model((splits.train_matrix[:1], splits.train_mask[:1]), training=False)
    num_params = int(model.count_params())

    @tf.function
    def train_step(r_b, m_b):
        with tf.GradientTape() as tape:
            total, mse, _ = model.compute_loss_components(r_b, m_b, r_b, m_b, training=True)
        grads = tape.gradient(total, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return mse

    train_curve: List[float] = []
    val_curve: List[float] = []
    best_val_rmse = float("inf")
    best_weights = model.get_weights()

    for epoch in range(epochs):
        order = rng.permutation(n_rows)
        for start in range(0, n_rows, batch_size):
            idx = order[start : start + batch_size]
            r_b = tf.convert_to_tensor(splits.train_matrix[idx], dtype=tf.float32)
            m_b = tf.convert_to_tensor(splits.train_mask[idx], dtype=tf.float32)
            train_step(r_b, m_b)

        # Evaluate full matrix reconstruction on train & val masks.
        preds_all = model.predict_ratings(
            tf.convert_to_tensor(splits.train_matrix, dtype=tf.float32),
            tf.convert_to_tensor(splits.train_mask, dtype=tf.float32),
        ).numpy()
        tr_rmse = rmse(splits.train_matrix, preds_all, splits.train_mask)
        va_rmse = rmse(splits.val_matrix, preds_all, splits.val_mask)
        train_curve.append(tr_rmse)
        val_curve.append(va_rmse)
        if va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            best_weights = model.get_weights()

    model.set_weights(best_weights)
    t0 = time.perf_counter()
    final_preds = model.predict_ratings(
        tf.convert_to_tensor(splits.train_matrix, dtype=tf.float32),
        tf.convert_to_tensor(splits.train_mask, dtype=tf.float32),
    ).numpy()
    infer_ms = (time.perf_counter() - t0) * 1000.0

    metrics = {
        "model": "I-AutoRec" if splits.mode == "item" else "U-AutoRec",
        "task": "rating",
        "rmse": rmse(splits.test_matrix, final_preds, splits.test_mask),
        "mae": mae(splits.test_matrix, final_preds, splits.test_mask),
        "val_rmse": best_val_rmse,
        "params": num_params,
        "infer_ms": infer_ms,
        "train_curve": train_curve,
        "val_curve": val_curve,
    }
    return model, metrics


def train_wide_and_deep_rating(
    vocab_sizes: Dict[str, int],
    splits: RatingRegressionSplits,
    epochs: int = 8,
    batch_size: int = 256,
    embed_dim: int = 16,
    lr: float = 2e-3,
    seed: int = 42,
) -> Tuple[WideAndDeep, Dict[str, Any]]:
    _set_seed(seed)
    rng = np.random.default_rng(seed)
    model = WideAndDeep(vocab_sizes=vocab_sizes, task="rating", embed_dim=embed_dim)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    sample = {k: tf.convert_to_tensor(v[:2]) for k, v in splits.train.items()}
    _ = model(sample, training=False)
    num_params = int(model.count_params())

    @tf.function
    def train_step(x_b, y_b):
        with tf.GradientTape() as tape:
            pred = tf.squeeze(model(x_b, training=True), axis=-1)
            loss = tf.reduce_mean(tf.square(pred - y_b))
            if model.losses:
                loss = loss + tf.add_n(model.losses)
        grads = tape.gradient(loss, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return loss

    train_curve: List[float] = []
    val_curve: List[float] = []
    best_val_rmse = float("inf")
    best_weights = model.get_weights()

    for _ in range(epochs):
        losses = []
        for x_b, y_b in _iter_dict_batches(
            splits.train, splits.train_y, batch_size=batch_size, shuffle=True, rng=rng
        ):
            losses.append(float(train_step(x_b, y_b).numpy()))
        va_pred, _ = _predict_in_batches(model, splits.val, batch_size=1024)
        va_rmse = rmse(splits.val_y, va_pred)
        train_curve.append(float(np.sqrt(np.mean(losses))))
        val_curve.append(va_rmse)
        if va_rmse < best_val_rmse:
            best_val_rmse = va_rmse
            best_weights = model.get_weights()

    model.set_weights(best_weights)
    te_pred, infer_ms = _predict_in_batches(model, splits.test, batch_size=1024)
    metrics = {
        "model": "Wide & Deep (Rating)",
        "task": "rating",
        "rmse": rmse(splits.test_y, te_pred),
        "mae": mae(splits.test_y, te_pred),
        "val_rmse": best_val_rmse,
        "params": num_params,
        "infer_ms": infer_ms,
        "train_curve": train_curve,
        "val_curve": val_curve,
    }
    return model, metrics


def train_ctr_model(
    model_name: str,
    model: tf.keras.Model,
    splits: CTRSequenceSplits,
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 2e-3,
    is_dien: bool = False,
    seed: int = 42,
) -> Tuple[tf.keras.Model, Dict[str, Any]]:
    _set_seed(seed)
    rng = np.random.default_rng(seed)
    optimizer = tf.keras.optimizers.Adam(learning_rate=lr)

    sample = {k: tf.convert_to_tensor(v[:2]) for k, v in splits.train.items()}
    _ = model(sample, training=False)
    num_params = int(model.count_params())

    @tf.function
    def train_step(x_b, y_b):
        with tf.GradientTape() as tape:
            if is_dien:
                logits, aux_loss = model.compute_logits_and_aux(x_b, training=True)
            else:
                logits = model.compute_logits(x_b, training=True)
                aux_loss = tf.constant(0.0, dtype=tf.float32)
            logits_1d = tf.squeeze(logits, axis=-1)
            bce = tf.reduce_mean(
                tf.nn.sigmoid_cross_entropy_with_logits(labels=y_b, logits=logits_1d)
            )
            total = bce + (model.aux_loss_weight * aux_loss if is_dien else 0.0)
            if model.losses:
                total = total + tf.add_n(model.losses)
        grads = tape.gradient(total, model.trainable_variables)
        optimizer.apply_gradients(zip(grads, model.trainable_variables))
        return bce

    train_loss_curve: List[float] = []
    val_auc_curve: List[float] = []
    best_val_auc = -1.0
    best_weights = model.get_weights()

    for _ in range(epochs):
        losses = []
        for x_b, y_b in _iter_dict_batches(
            splits.train, splits.train_y, batch_size=batch_size, shuffle=True, rng=rng
        ):
            losses.append(float(train_step(x_b, y_b).numpy()))
        va_prob, _ = _predict_in_batches(model, splits.val, batch_size=1024)
        va_auc = roc_auc(splits.val_y, va_prob)
        train_loss_curve.append(float(np.mean(losses)))
        val_auc_curve.append(va_auc)
        if va_auc > best_val_auc:
            best_val_auc = va_auc
            best_weights = model.get_weights()

    model.set_weights(best_weights)
    te_prob, infer_ms = _predict_in_batches(model, splits.test, batch_size=1024)
    te_auc = roc_auc(splits.test_y, te_prob)
    te_logloss = binary_logloss(splits.test_y, te_prob)

    # Top-K leave-one-out ranking evaluation.
    rank_probs, _ = _predict_in_batches(model, splits.ranking_features, batch_size=1024)
    rank_mat = rank_probs.reshape(splits.ranking_num_users, splits.ranking_num_candidates)
    target_ranks = compute_target_ranks(rank_mat)
    hr10 = hit_rate_at_k(target_ranks, k=10)
    ndcg10 = ndcg_at_k(target_ranks, k=10)

    metrics = {
        "model": model_name,
        "task": "ctr",
        "auc": te_auc,
        "logloss": te_logloss,
        "hr10": hr10,
        "ndcg10": ndcg10,
        "val_auc": best_val_auc,
        "params": num_params,
        "infer_ms": infer_ms,
        "train_curve": train_loss_curve,
        "val_curve": val_auc_curve,
    }
    return model, metrics


def _select_curated_movies(dataset: RecSysDataset, target_count: int = 60) -> List[int]:
    """Select recognizable MovieLens movies across genres, padded with top-rated popular items."""
    counts = dataset.ratings.groupby("item_id").size().to_dict()
    selected: List[int] = []
    seen = set()

    for prefix in CURATED_TITLE_PREFIXES:
        matches = dataset.items[
            dataset.items["title"].str.lower().str.contains(prefix.lower(), regex=False)
        ]
        if len(matches) > 0:
            # Prefer highest interaction count if substring matches multiple items.
            best_row = max(
                matches.itertuples(index=False),
                key=lambda r: counts.get(int(r.item_id), 0),
            )
            iid = int(best_row.item_id)
            if iid not in seen:
                seen.add(iid)
                selected.append(iid)
        if len(selected) >= target_count:
            break

    if len(selected) < target_count:
        popular = sorted(
            dataset.items["item_id"].astype(int).tolist(),
            key=lambda iid: counts.get(iid, 0),
            reverse=True,
        )
        for iid in popular:
            if iid not in seen:
                seen.add(iid)
                selected.append(iid)
            if len(selected) >= target_count:
                break

    return selected[:target_count]


def _pca_2d(embeddings: np.ndarray) -> np.ndarray:
    centered = embeddings - np.mean(embeddings, axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[:2].T
    # Normalize to [-1, 1] range for clean canvas plotting.
    max_abs = float(np.max(np.abs(proj))) if proj.size > 0 else 1.0
    if max_abs > 1e-12:
        proj = proj / max_abs
    return proj.astype(np.float32)


def _export_dice_params(dice_layer) -> Dict[str, Any]:
    bn_weights = dice_layer.bn.get_weights()  # [moving_mean, moving_variance]
    return {
        "moving_mean": bn_weights[0],
        "moving_var": bn_weights[1],
        "alpha": dice_layer.alpha.numpy(),
        "eps": dice_layer.epsilon,
    }


def _export_dense_params(dense_layer) -> Dict[str, Any]:
    w, b = dense_layer.get_weights()
    return {"w": w, "b": b}


def _export_gru_params(gru_layer) -> Dict[str, Any]:
    kernel, rec_kernel, bias = gru_layer.get_weights()
    # Keras 3 GRU with reset_after=True has bias shape (2, 3 * units), gate order [z, r, h].
    return {
        "kernel": kernel,
        "recurrent_kernel": rec_kernel,
        "bias_in": bias[0],
        "bias_rec": bias[1],
        "reset_after": bool(gru_layer.reset_after),
    }


def _export_augru_params(augru_layer: AUGRULayer) -> Dict[str, Any]:
    return {
        "W_r": augru_layer.kernel_r.numpy(),
        "U_r": augru_layer.recurrent_r.numpy(),
        "b_r": augru_layer.bias_r.numpy(),
        "W_u": augru_layer.kernel_u.numpy(),
        "U_u": augru_layer.recurrent_u.numpy(),
        "b_u": augru_layer.bias_u.numpy(),
        "W_h": augru_layer.kernel_h.numpy(),
        "U_h": augru_layer.recurrent_h.numpy(),
        "b_h": augru_layer.bias_h.numpy(),
    }


def _verify_js_math_parity(din: DIN, dien: DIEN, sample_batch: Dict[str, np.ndarray]) -> None:
    """Assert numpy reference of our exported GRU/AUGRU/Dice math matches TF2 outputs."""
    def sig(x):
        return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))

    def dice_np(x, p):
        xn = (x - p["moving_mean"]) / np.sqrt(p["moving_var"] + p["eps"])
        prob = sig(xn)
        return prob * x + (1.0 - prob) * p["alpha"] * x

    tf_b = {k: tf.convert_to_tensor(v) for k, v in sample_batch.items()}
    tf_din_p, tf_din_att = din.predict_with_attention(tf_b)
    tf_dien_p, tf_dien_att, tf_dien_gate = dien.predict_with_evolution(tf_b)

    # Check DIN attention parity.
    it_w = din.item_emb.get_weights()[0]
    ge_w = din.genre_emb.get_weights()[0]
    q = np.concatenate([it_w[sample_batch["item_id"][0]], ge_w[sample_batch["genre_id"][0]]])
    h_it = sample_batch["hist_item_ids"][0]
    h_ge = sample_batch["hist_genre_ids"][0]
    h_m = sample_batch["hist_mask"][0].astype(np.float32)
    keys = np.concatenate([it_w[h_it], ge_w[h_ge]], axis=-1)
    q_t = np.tile(q[None, :], (keys.shape[0], 1))
    att_in = np.concatenate([keys, q_t, keys - q_t, keys * q_t], axis=-1)
    fc1 = _export_dense_params(din.attention.dense1)
    d1 = _export_dice_params(din.attention.dice1)
    fc2 = _export_dense_params(din.attention.dense2)
    a_h = dice_np(att_in @ fc1["w"] + fc1["b"], d1)
    a_s = (a_h @ fc2["w"] + fc2["b"])[:, 0] * h_m
    np.testing.assert_allclose(a_s, tf_din_att.numpy()[0], atol=1e-4)

    # Check DIEN GRU + bilinear att + AUGRU parity.
    it_w2 = dien.item_emb.get_weights()[0]
    ge_w2 = dien.genre_emb.get_weights()[0]
    q2 = np.concatenate([it_w2[sample_batch["item_id"][0]], ge_w2[sample_batch["genre_id"][0]]])
    keys2 = np.concatenate([it_w2[h_it], ge_w2[h_ge]], axis=-1)
    gp = _export_gru_params(dien.interest_gru)
    u = keys2.shape[1]
    h_prev = np.zeros(u, dtype=np.float32)
    h_seq = []
    for t in range(keys2.shape[0]):
        x = keys2[t]
        mx = x @ gp["kernel"] + gp["bias_in"]
        mr = h_prev @ gp["recurrent_kernel"] + gp["bias_rec"]
        z = sig(mx[:u] + mr[:u])
        r = sig(mx[u : 2 * u] + mr[u : 2 * u])
        hh = np.tanh(mx[2 * u :] + r * mr[2 * u :])
        h_prev = z * h_prev + (1.0 - z) * hh
        h_seq.append(h_prev * h_m[t])
    h_seq = np.stack(h_seq, axis=0)
    proj = h_seq @ dien.att_weight.numpy()
    raw = np.sum(proj * q2[None, :], axis=-1)
    masked = np.where(h_m > 0.5, raw, -1e9)
    em = np.exp(masked - np.max(masked))
    att = em / np.sum(em) * h_m
    denom = np.sum(att)
    att = att / denom if denom > 0 else np.zeros_like(att)
    np.testing.assert_allclose(att, tf_dien_att.numpy()[0], atol=1e-4)

    ap = _export_augru_params(dien.augru)
    s = np.zeros(u, dtype=np.float32)
    g_norms = []
    for t in range(keys2.shape[0]):
        xt = h_seq[t]
        rt = sig(xt @ ap["W_r"] + s @ ap["U_r"] + ap["b_r"])
        ut = sig(xt @ ap["W_u"] + s @ ap["U_u"] + ap["b_u"])
        up = att[t] * ut
        ct = np.tanh(xt @ ap["W_h"] + (rt * s) @ ap["U_h"] + ap["b_h"])
        s = (1.0 - up) * s + up * ct
        g_norms.append(float(np.mean(up)))
    np.testing.assert_allclose(np.asarray(g_norms), tf_dien_gate.numpy()[0], atol=1e-4)


def export_studio_json(
    out_path: str | Path,
    dataset: RecSysDataset,
    ctr_splits: CTRSequenceSplits,
    autorec_i_splits: AutoRecSplits,
    autorec_u_splits: AutoRecSplits,
    i_autorec: AutoRec,
    u_autorec: AutoRec,
    wide_deep: WideAndDeep,
    pnn: PNN,
    dcn: DeepAndCross,
    din: DIN,
    dien: DIEN,
    all_metrics: List[Dict[str, Any]],
) -> Path:
    """Export real trained TF2 artifacts to a compact JSON for the zero-build Studio web app."""
    # Verify exact numpy/JS math parity before serializing weights.
    probe = {k: v[:1] for k, v in ctr_splits.test.items()}
    _verify_js_math_parity(din, dien, probe)

    curated_ids = _select_curated_movies(dataset, target_count=60)
    items_idx = dataset.items.set_index("item_id")

    # Compute AutoRec predictions for curated movies averaged across active users & sample users.
    i_preds_all = i_autorec.predict_ratings(
        tf.convert_to_tensor(autorec_i_splits.train_matrix, dtype=tf.float32),
        tf.convert_to_tensor(autorec_i_splits.train_mask, dtype=tf.float32),
    ).numpy()
    u_preds_all = u_autorec.predict_ratings(
        tf.convert_to_tensor(autorec_u_splits.train_matrix, dtype=tf.float32),
        tf.convert_to_tensor(autorec_u_splits.train_mask, dtype=tf.float32),
    ).numpy()

    # Use DIN's concatenated [item_emb, genre_emb] for PCA latent map and neighbor search.
    din_item_w = din.item_emb.get_weights()[0]
    din_genre_w = din.genre_emb.get_weights()[0]
    dien_item_w = dien.item_emb.get_weights()[0]
    dien_genre_w = dien.genre_emb.get_weights()[0]

    # Mean user profile embeddings for live browser forward pass.
    din_mean_user = np.mean(din.user_emb.get_weights()[0][1:], axis=0)
    din_mean_gender = np.mean(din.gender_emb.get_weights()[0][1:], axis=0)
    din_mean_age = np.mean(din.age_emb.get_weights()[0][1:], axis=0)
    din_mean_occ = np.mean(din.occ_emb.get_weights()[0][1:], axis=0)
    dien_mean_user = np.mean(dien.user_emb.get_weights()[0][1:], axis=0)
    dien_mean_gender = np.mean(dien.gender_emb.get_weights()[0][1:], axis=0)
    dien_mean_age = np.mean(dien.age_emb.get_weights()[0][1:], axis=0)
    dien_mean_occ = np.mean(dien.occ_emb.get_weights()[0][1:], axis=0)

    din_concat_embs = np.stack(
        [
            np.concatenate([din_item_w[iid], din_genre_w[int(items_idx.loc[iid, "genre_id"])]])
            for iid in curated_ids
        ],
        axis=0,
    )
    coords_2d = _pca_2d(din_concat_embs)
    span = max(ctr_splits.year_max - ctr_splits.year_min, 1.0)
    rating_counts = dataset.ratings.groupby("item_id").size().to_dict()
    rating_means = dataset.ratings.groupby("item_id")["rating"].mean().to_dict()

    def _clean_short_title(raw_title: str) -> str:
        t = str(raw_title).split(" (")[0].strip().rstrip(".")
        for suffix in (", The", ", A", ", An"):
            if t.endswith(suffix):
                t = t[: -len(suffix)].strip()
        if ":" in t and len(t) > 20:
            t = t.split(":", 1)[0].strip()
        if len(t) > 22:
            t = t.split(" and ", 1)[0].split(" the ", 1)[0].strip()
        if len(t) > 22:
            t = t[:21].rsplit(" ", 1)[0]
        return t

    movies_export = []
    for idx, iid in enumerate(curated_ids):
        row = items_idx.loc[iid]
        gid = int(row["genre_id"])
        yr = float(row["release_year"])
        yr_norm = float(np.clip((yr - ctr_splits.year_min) / span, 0.0, 1.0))
        i_auto_mean = float(np.mean(i_preds_all[iid - 1, :]))
        u_auto_mean = float(np.mean(u_preds_all[:, iid - 1]))
        movies_export.append(
            {
                "idx": idx,
                "item_id": int(iid),
                "title": str(row["title"]),
                "short_title": _clean_short_title(row["title"]),
                "year": int(yr),
                "year_norm": yr_norm,
                "genre_id": gid,
                "genre": str(row["genre_name"]),
                "avg_rating": float(rating_means.get(iid, 3.5)),
                "num_ratings": int(rating_counts.get(iid, 0)),
                "i_autorec_mean": i_auto_mean,
                "u_autorec_mean": u_auto_mean,
                "x": float(coords_2d[idx, 0]),
                "y": float(coords_2d[idx, 1]),
                "din_vec": np.concatenate([din_item_w[iid], din_genre_w[gid]]),
                "dien_vec": np.concatenate([dien_item_w[iid], dien_genre_w[gid]]),
            }
        )

    # 6x6 real interaction matrices across Wide & Deep, IPNN, and DCN-v2.
    sample_batch = {k: tf.convert_to_tensor(v[:512]) for k, v in ctr_splits.test.items()}
    wd_raw = wide_deep.extract_field_interaction_matrix()
    pnn_raw = pnn.compute_pairwise_strength(sample_batch)
    dcn_raw = dcn.extract_cross_field_matrix()

    # Precompute real TF2 CTR scores for every (gender, age, occupation_subset, movie) combo.
    # Choose top 5 most common occupations in the dataset so combos stay compact (2*5*5*60=3000).
    top_occs = (
        dataset.users["occupation_id"].value_counts().head(5).index.astype(int).tolist()
    )
    rep_user_id = int(dataset.users["user_id"].iloc[0])
    gender_opts = [{"id": 1, "label": "Female"}, {"id": 2, "label": "Male"}]
    age_opts = [{"id": i, "label": dataset.age_bucket_names[i]} for i in range(1, 6)]
    occ_opts = [{"id": oid, "label": dataset.occupation_names[oid].title()} for oid in top_occs]

    combo_grid = {
        "user_id": [],
        "item_id": [],
        "genre_id": [],
        "gender_id": [],
        "age_id": [],
        "occupation_id": [],
        "release_year": [],
    }
    for g in gender_opts:
        for a in age_opts:
            for o in occ_opts:
                for m in movies_export:
                    combo_grid["user_id"].append(rep_user_id)
                    combo_grid["item_id"].append(m["item_id"])
                    combo_grid["genre_id"].append(m["genre_id"])
                    combo_grid["gender_id"].append(g["id"])
                    combo_grid["age_id"].append(a["id"])
                    combo_grid["occupation_id"].append(o["id"])
                    combo_grid["release_year"].append(m["year_norm"])
    combo_np = {
        k: np.asarray(v, dtype=np.float32 if k == "release_year" else np.int32)
        for k, v in combo_grid.items()
    }
    wd_combo, _ = _predict_in_batches(wide_deep, combo_np, batch_size=2048)
    pnn_combo, _ = _predict_in_batches(pnn, combo_np, batch_size=2048)
    dcn_combo, _ = _predict_in_batches(dcn, combo_np, batch_size=2048)

    # Pick 4 watch-history personas mapped strictly to curated indices.
    def _find_by_titles(tokens: List[str]) -> List[int]:
        out = []
        for tok in tokens:
            for m in movies_export:
                if tok.lower() in m["title"].lower() and m["idx"] not in out:
                    out.append(m["idx"])
                    break
        return out

    def _find_by_genres(target_genres: List[str], limit: int = 8) -> List[int]:
        return [m["idx"] for m in movies_export if m["genre"] in target_genres][:limit]

    scifi_idx = _find_by_titles(
        ["Star Wars", "Empire Strikes", "Return of the Jedi", "Blade Runner", "Terminator 2", "Terminator,", "Alien (1979)", "Aliens (1986)"]
    ) or _find_by_genres(["Action", "Sci-Fi"], 8)
    comedy_idx = _find_by_titles(
        ["Sleepless in Seattle", "When Harry Met Sally", "Groundhog Day", "Annie Hall", "Monty Python"]
    ) or _find_by_genres(["Comedy", "Romance"], 5)
    anim_idx = _find_by_genres(["Animation", "Children"], 7) or _find_by_titles(["Toy Story", "Lion King", "Aladdin"])
    crime_idx = _find_by_genres(["Crime", "Film-Noir"], 7)
    horror_idx = _find_by_genres(["Horror", "Thriller", "Mystery"], 7)

    personas = [
        {
            "id": "scifi",
            "label": "Sci-Fi Buff",
            "desc": "Classic space operas & cyberpunk progression",
            "history": scifi_idx[:7],
            "default_target": scifi_idx[7] if len(scifi_idx) > 7 else 0,
        },
        {
            "id": "drift",
            "label": "Taste Shift",
            "desc": "Started on Sci-Fi, recently drifted to Comedy/Romance",
            "history": scifi_idx[:4] + comedy_idx[:4],
            "default_target": comedy_idx[4] if len(comedy_idx) > 4 else comedy_idx[-1] if comedy_idx else 0,
        },
        {
            "id": "family",
            "label": "Animation",
            "desc": "Animated & family-friendly watch history",
            "history": anim_idx[:6],
            "default_target": scifi_idx[0] if scifi_idx else 0,
        },
        {
            "id": "noir",
            "label": "Crime & Noir",
            "desc": "Gangster dramas and classic noir mysteries",
            "history": crime_idx[:6],
            "default_target": horror_idx[0] if horror_idx else 0,
        },
    ]

    # AutoRec user-level rating comparison across 3 real active MovieLens users.
    user_activity = np.sum(autorec_u_splits.train_mask, axis=1)
    top_users = np.argsort(user_activity)[::-1][:3]
    autorec_examples = []
    for u0 in top_users:
        uid = int(u0 + 1)
        u_row = []
        for m in movies_export[:20]:
            c = m["item_id"] - 1
            actual = float(
                autorec_u_splits.train_matrix[u0, c]
                + autorec_u_splits.val_matrix[u0, c]
                + autorec_u_splits.test_matrix[u0, c]
            )
            u_row.append(
                {
                    "idx": m["idx"],
                    "title": m["short_title"],
                    "genre": m["genre"],
                    "actual": actual if actual > 0 else None,
                    "i_pred": float(i_preds_all[c, u0]),
                    "u_pred": float(u_preds_all[u0, c]),
                }
            )
        autorec_examples.append({"user_id": uid, "ratings": u_row})

    payload = {
        "meta": {
            "dataset": "MovieLens-100K" if dataset.vocab_sizes["user_id"] > 500 else "Synthetic",
            "num_users": dataset.vocab_sizes["user_id"] - 1,
            "num_items": dataset.vocab_sizes["item_id"] - 1,
            "num_ratings": int(len(dataset.ratings)),
            "embed_dim": int(din.embed_dim),
            "seq_dim": int(din.embed_dim * 2),
            "max_seq_len": int(ctr_splits.max_seq_len),
            "ranking_users": int(ctr_splits.ranking_num_users),
        },
        "benchmarks": all_metrics,
        "field_names": FIELD_DISPLAY_NAMES,
        "cross_matrices": {
            "wide_and_deep": _normalize_matrix(wd_raw),
            "pnn": _normalize_matrix(pnn_raw),
            "dcn_v2": _normalize_matrix(dcn_raw),
        },
        "profile_options": {
            "genders": gender_opts,
            "ages": age_opts,
            "occupations": occ_opts,
        },
        "profile_scores": {
            "num_movies": len(movies_export),
            "wide_and_deep": wd_combo,
            "pnn": pnn_combo,
            "dcn_v2": dcn_combo,
        },
        "movies": movies_export,
        "personas": personas,
        "autorec_examples": autorec_examples,
        "din_weights": {
            "mean_context": np.concatenate([din_mean_user, din_mean_gender, din_mean_age, din_mean_occ]),
            "att_fc1": _export_dense_params(din.attention.dense1),
            "att_dice1": _export_dice_params(din.attention.dice1),
            "att_fc2": _export_dense_params(din.attention.dense2),
            "mlp_fc0": _export_dense_params(din.mlp_dense[0]),
            "mlp_dice0": _export_dice_params(din.mlp_dice[0]),
            "mlp_fc1": _export_dense_params(din.mlp_dense[1]),
            "mlp_dice1": _export_dice_params(din.mlp_dice[1]),
            "out": _export_dense_params(din.out_layer),
        },
        "dien_weights": {
            "mean_context": np.concatenate([dien_mean_user, dien_mean_gender, dien_mean_age, dien_mean_occ]),
            "gru": _export_gru_params(dien.interest_gru),
            "W_att": dien.att_weight.numpy(),
            "augru": _export_augru_params(dien.augru),
            "mlp_fc0": _export_dense_params(dien.mlp_dense[0]),
            "mlp_dice0": _export_dice_params(dien.mlp_dice[0]),
            "mlp_fc1": _export_dense_params(dien.mlp_dense[1]),
            "mlp_dice1": _export_dice_params(dien.mlp_dice[1]),
            "out": _export_dense_params(dien.out_layer),
        },
    }

    target = Path(out_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    compact = _round_nested(payload, decimals=4)
    target.write_text(json.dumps(compact, separators=(",", ":")), encoding="utf-8")
    return target


def run_benchmark(
    dataset_name: str = "ml-100k",
    data_dir: str = "./dataset",
    epochs: int = 8,
    autorec_epochs: int = 40,
    batch_size: int = 256,
    embed_dim: int = 16,
    max_seq_len: int = 20,
    seed: int = 42,
    output_json: Optional[str] = None,
    export_web: Optional[str] = None,
) -> Dict[str, Any]:
    if dataset_name == "synthetic":
        dataset = make_synthetic_movielens(seed=seed)
        max_rank_users = 80
    else:
        dataset = load_movielens(variant=dataset_name, data_dir=data_dir)
        max_rank_users = 250

    print(
        f"[RecSys-tf2] Dataset={dataset_name} | users={dataset.vocab_sizes['user_id']-1} "
        f"| items={dataset.vocab_sizes['item_id']-1} | ratings={len(dataset.ratings)}"
    )

    # 1. Rating Prediction Benchmark
    i_splits = build_autorec_splits(dataset, mode="item", seed=seed)
    u_splits = build_autorec_splits(dataset, mode="user", seed=seed)
    reg_splits = build_rating_regression_splits(dataset, seed=seed)

    hidden = (128,) if dataset_name == "synthetic" else (256,)
    u_autorec, m_u_auto = train_autorec(
        u_splits, epochs=autorec_epochs, batch_size=128, hidden_units=hidden, seed=seed
    )
    i_autorec, m_i_auto = train_autorec(
        i_splits, epochs=autorec_epochs, batch_size=128, hidden_units=hidden, seed=seed
    )
    wd_reg, m_wd_reg = train_wide_and_deep_rating(
        dataset.vocab_sizes,
        reg_splits,
        epochs=epochs,
        batch_size=batch_size,
        embed_dim=embed_dim,
        seed=seed,
    )
    del wd_reg

    # 2. Chronological CTR & Top-K Ranking Benchmark
    ctr_splits = build_ctr_sequence_splits(
        dataset,
        max_seq_len=max_seq_len,
        neg_ratio=1,
        num_ranking_negatives=99,
        max_train_per_user=40,
        max_ranking_users=max_rank_users,
        seed=seed,
    )
    print(
        f"[CTR Split] train={len(ctr_splits.train_y)} | val={len(ctr_splits.val_y)} "
        f"| test={len(ctr_splits.test_y)} | rank_users={ctr_splits.ranking_num_users}"
    )

    wd_ctr, m_wd_ctr = train_ctr_model(
        "Wide & Deep",
        WideAndDeep(dataset.vocab_sizes, task="ctr", embed_dim=embed_dim),
        ctr_splits,
        epochs=epochs,
        batch_size=batch_size,
        lr=2e-3,
        seed=seed,
    )
    pnn_ctr, m_pnn = train_ctr_model(
        "PNN (IPNN)",
        PNN(dataset.vocab_sizes, product_type="inner", embed_dim=embed_dim),
        ctr_splits,
        epochs=epochs,
        batch_size=batch_size,
        lr=2e-3,
        seed=seed,
    )
    dcn_ctr, m_dcn = train_ctr_model(
        "DCN-v2",
        DeepAndCross(dataset.vocab_sizes, embed_dim=embed_dim, num_cross_layers=3, cross_mode="matrix"),
        ctr_splits,
        epochs=epochs,
        batch_size=batch_size,
        lr=2e-3,
        seed=seed,
    )
    din_ctr, m_din = train_ctr_model(
        "DIN",
        DIN(dataset.vocab_sizes, embed_dim=embed_dim, att_hidden=32, use_softmax_att=False),
        ctr_splits,
        epochs=epochs,
        batch_size=batch_size,
        lr=2e-3,
        seed=seed,
    )
    dien_ctr, m_dien = train_ctr_model(
        "DIEN",
        DIEN(dataset.vocab_sizes, embed_dim=embed_dim, aux_loss_weight=0.2),
        ctr_splits,
        epochs=epochs,
        batch_size=batch_size,
        lr=2e-3,
        is_dien=True,
        seed=seed,
    )

    all_metrics = [m_u_auto, m_i_auto, m_wd_reg, m_wd_ctr, m_pnn, m_dcn, m_din, m_dien]

    print("\n=== Rating Prediction (1-5 Star Scale) ===")
    print(f"{'Model':<22} | {'RMSE':>7} | {'MAE':>7} | {'Params':>10}")
    for m in all_metrics[:3]:
        print(f"{m['model']:<22} | {m['rmse']:>7.4f} | {m['mae']:>7.4f} | {m['params']:>10,}")

    print("\n=== Chronological CTR & Top-10 Ranking ===")
    print(f"{'Model':<14} | {'AUC':>7} | {'LogLoss':>8} | {'HR@10':>7} | {'NDCG@10':>8} | {'Params':>9}")
    for m in all_metrics[3:]:
        print(
            f"{m['model']:<14} | {m['auc']:>7.4f} | {m['logloss']:>8.4f} "
            f"| {m['hr10']:>7.4f} | {m['ndcg10']:>8.4f} | {m['params']:>9,}"
        )

    result = {
        "dataset": dataset_name,
        "seed": seed,
        "epochs": epochs,
        "autorec_epochs": autorec_epochs,
        "embed_dim": embed_dim,
        "metrics": _round_nested(all_metrics, decimals=5),
    }
    if output_json:
        p = Path(output_json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"\nSaved benchmark JSON -> {p}")

    if export_web:
        web_p = export_studio_json(
            export_web,
            dataset=dataset,
            ctr_splits=ctr_splits,
            autorec_i_splits=i_splits,
            autorec_u_splits=u_splits,
            i_autorec=i_autorec,
            u_autorec=u_autorec,
            wide_deep=wd_ctr,
            pnn=pnn_ctr,
            dcn=dcn_ctr,
            din=din_ctr,
            dien=dien_ctr,
            all_metrics=all_metrics,
        )
        size_kb = web_p.stat().st_size / 1024.0
        print(f"Exported Studio JSON -> {web_p} ({size_kb:.1f} KB)")

    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark all 6 RecSys-tf2 algorithms.")
    parser.add_argument("--dataset", choices=["synthetic", "ml-100k", "ml-1m"], default="ml-100k")
    parser.add_argument("--data-dir", default="./dataset")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--autorec-epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--embed-dim", type=int, default=16)
    parser.add_argument("--max-seq-len", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--export-web", default=None)
    args = parser.parse_args()

    run_benchmark(
        dataset_name=args.dataset,
        data_dir=args.data_dir,
        epochs=args.epochs,
        autorec_epochs=args.autorec_epochs,
        batch_size=args.batch_size,
        embed_dim=args.embed_dim,
        max_seq_len=args.max_seq_len,
        seed=args.seed,
        output_json=args.output_json,
        export_web=args.export_web,
    )


if __name__ == "__main__":
    main()
