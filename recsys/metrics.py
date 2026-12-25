"""Exact evaluation metrics for rating prediction, CTR prediction, and Top-K ranking."""

from __future__ import annotations

import numpy as np


def _to_numpy(arr) -> np.ndarray:
    if hasattr(arr, "numpy"):
        arr = arr.numpy()
    return np.asarray(arr, dtype=np.float64)


def rmse(y_true, y_pred, mask=None) -> float:
    """Root Mean Squared Error over observed (masked) entries."""
    yt = _to_numpy(y_true)
    yp = _to_numpy(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")
    diff_sq = (yt - yp) ** 2
    if mask is not None:
        m = _to_numpy(mask)
        if m.shape != yt.shape:
            raise ValueError(f"Mask shape mismatch: mask={m.shape}, y_true={yt.shape}")
        denom = float(np.sum(m))
        if denom == 0.0:
            return 0.0
        return float(np.sqrt(np.sum(diff_sq * m) / denom))
    if diff_sq.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(diff_sq)))


def mae(y_true, y_pred, mask=None) -> float:
    """Mean Absolute Error over observed (masked) entries."""
    yt = _to_numpy(y_true)
    yp = _to_numpy(y_pred)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_pred={yp.shape}")
    abs_err = np.abs(yt - yp)
    if mask is not None:
        m = _to_numpy(mask)
        if m.shape != yt.shape:
            raise ValueError(f"Mask shape mismatch: mask={m.shape}, y_true={yt.shape}")
        denom = float(np.sum(m))
        if denom == 0.0:
            return 0.0
        return float(np.sum(abs_err * m) / denom)
    if abs_err.size == 0:
        return 0.0
    return float(np.mean(abs_err))


def roc_auc(y_true, y_score) -> float:
    """Exact tie-aware ROC-AUC using average-rank Mann-Whitney U statistic."""
    yt = _to_numpy(y_true).ravel()
    ys = _to_numpy(y_score).ravel()
    if yt.shape != ys.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_score={ys.shape}")
    pos_mask = yt > 0.5
    n_pos = int(np.sum(pos_mask))
    n_neg = int(yt.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5

    order = np.argsort(ys, kind="mergesort")
    sorted_scores = ys[order]
    ranks = np.empty(yt.size, dtype=np.float64)

    # Assign 1-based average ranks for ties.
    i = 0
    n = sorted_scores.size
    while i < n:
        j = i + 1
        while j < n and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j

    sum_pos_ranks = float(np.sum(ranks[pos_mask]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def binary_logloss(y_true, y_prob, eps: float = 1e-7) -> float:
    """Binary cross-entropy (LogLoss) with numerical clipping."""
    yt = _to_numpy(y_true).ravel()
    yp = np.clip(_to_numpy(y_prob).ravel(), eps, 1.0 - eps)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch: y_true={yt.shape}, y_prob={yp.shape}")
    if yt.size == 0:
        return 0.0
    loss = -(yt * np.log(yp) + (1.0 - yt) * np.log(1.0 - yp))
    return float(np.mean(loss))


def compute_target_ranks(scores_by_user: np.ndarray) -> np.ndarray:
    """Compute 1-based rank of column 0 (the held-out positive item) per row.

    Ties are broken conservatively by placing the positive behind equal-score
    negatives (plus half? No: exact strict-greater + tie count / 2 would give
    mean rank; we use strict greater + 1 + 0.5 * equal_negatives for unbiased
    tie handling when two models output identical scores).
    """
    scores = _to_numpy(scores_by_user)
    if scores.ndim != 2 or scores.shape[1] < 2:
        raise ValueError(f"Expected 2D array with >=2 columns, got {scores.shape}")
    pos_scores = scores[:, 0:1]
    neg_scores = scores[:, 1:]
    greater = np.sum(neg_scores > pos_scores, axis=1)
    equal = np.sum(neg_scores == pos_scores, axis=1)
    return 1.0 + greater + 0.5 * equal


def hit_rate_at_k(target_ranks, k: int = 10) -> float:
    """Hit Rate @ K given 1-based ranks of the target positive item."""
    ranks = _to_numpy(target_ranks).ravel()
    if ranks.size == 0:
        return 0.0
    return float(np.mean(ranks <= float(k)))


def ndcg_at_k(target_ranks, k: int = 10) -> float:
    """Normalized Discounted Cumulative Gain @ K for single-target leave-one-out."""
    ranks = _to_numpy(target_ranks).ravel()
    if ranks.size == 0:
        return 0.0
    hits = ranks <= float(k)
    gains = np.where(hits, 1.0 / np.log2(ranks + 1.0), 0.0)
    return float(np.mean(gains))
