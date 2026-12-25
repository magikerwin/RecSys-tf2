"""Tests for evaluation metrics and leakage-free data split protocols."""

import numpy as np

from recsys.data import (
    build_autorec_splits,
    build_ctr_sequence_splits,
    build_rating_regression_splits,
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


def test_rating_metrics_exact_and_masked():
    y_true = np.array([[5.0, 3.0, 1.0], [4.0, 2.0, 5.0]])
    y_pred = np.array([[4.0, 3.0, 99.0], [2.0, 2.0, 5.0]])
    mask = np.array([[1.0, 1.0, 0.0], [1.0, 1.0, 1.0]])

    # Errors on masked entries: [1, 0, 2, 0, 0] -> MSE = 5/5 = 1, RMSE = 1, MAE = 3/5 = 0.6.
    assert np.isclose(rmse(y_true, y_pred, mask=mask), 1.0)
    assert np.isclose(mae(y_true, y_pred, mask=mask), 0.6)
    assert np.isclose(rmse(np.array([1.0, 3.0]), np.array([2.0, 5.0])), np.sqrt(2.5))
    assert np.isclose(mae(np.array([1.0, 3.0]), np.array([2.0, 5.0])), 1.5)


def test_ranking_and_ctr_metrics_exact():
    y_true = np.array([0, 0, 1, 1])
    y_score = np.array([0.1, 0.4, 0.35, 0.8])
    assert np.isclose(roc_auc(y_true, y_score), 0.75)
    assert np.isclose(roc_auc([1, 1, 1], [0.2, 0.5, 0.9]), 0.5)
    assert np.isclose(roc_auc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)

    p = np.array([0.9, 0.2])
    expected_ll = -(np.log(0.9) + np.log(0.8)) / 2.0
    assert np.isclose(binary_logloss([1, 0], p), expected_ll)

    scores = np.array(
        [
            [0.9, 0.2, 0.5, 0.1],  # rank 1
            [0.3, 0.8, 0.6, 0.1],  # rank 3
            [0.1, 0.9, 0.8, 0.7],  # rank 4
        ]
    )
    ranks = compute_target_ranks(scores)
    np.testing.assert_allclose(ranks, [1.0, 3.0, 4.0])
    assert np.isclose(hit_rate_at_k(ranks, k=3), 2.0 / 3.0)
    expected_ndcg = (1.0 / np.log2(2.0) + 1.0 / np.log2(4.0) + 0.0) / 3.0
    assert np.isclose(ndcg_at_k(ranks, k=3), expected_ndcg)


def test_autorec_splits_disjoint_and_exact_count():
    ds = make_synthetic_movielens(num_users=40, num_items=30, num_interactions=800, seed=7)
    for mode in ("item", "user"):
        splits = build_autorec_splits(ds, mode=mode, seed=7)
        assert float(np.sum(splits.train_mask * splits.val_mask)) == 0.0
        assert float(np.sum(splits.train_mask * splits.test_mask)) == 0.0
        assert float(np.sum(splits.val_mask * splits.test_mask)) == 0.0

        total_split = (
            np.sum(splits.train_mask) + np.sum(splits.val_mask) + np.sum(splits.test_mask)
        )
        unique_pairs = len(ds.ratings[["user_id", "item_id"]].drop_duplicates())
        assert int(total_split) == unique_pairs
        assert 1.0 <= splits.global_mean <= 5.0


def test_rating_regression_alignment_and_disjointness():
    """Regression test preventing the 2021 unshuffled-feature/shuffled-target bug."""
    ds = make_synthetic_movielens(num_users=30, num_items=25, num_interactions=600, seed=11)
    splits = build_rating_regression_splits(ds, seed=11)

    lookup = {
        (int(r.user_id), int(r.item_id)): float(r.rating)
        for r in ds.ratings.itertuples(index=False)
    }
    seen_pairs = set()
    for feats, ys in (
        (splits.train, splits.train_y),
        (splits.val, splits.val_y),
        (splits.test, splits.test_y),
    ):
        for u, it, y in zip(feats["user_id"], feats["item_id"], ys):
            pair = (int(u), int(it))
            assert pair not in seen_pairs
            seen_pairs.add(pair)
            assert np.isclose(lookup[pair], float(y))


def test_ctr_sequence_chronological_and_left_aligned():
    ds = make_synthetic_movielens(num_users=35, num_items=40, num_interactions=900, seed=13)
    splits = build_ctr_sequence_splits(
        ds, max_seq_len=10, neg_ratio=1, num_ranking_negatives=9, seed=13
    )

    ts_lookup = {
        (int(r.user_id), int(r.item_id)): int(r.timestamp)
        for r in ds.ratings.itertuples(index=False)
    }

    assert splits.ranking_num_users > 0
    assert splits.ranking_num_candidates == 10

    for feats, ys in ((splits.train, splits.train_y), (splits.test, splits.test_y)):
        for i in range(len(ys)):
            uid = int(feats["user_id"][i])
            target_it = int(feats["item_id"][i])
            mask = feats["hist_mask"][i]
            hist_it = feats["hist_item_ids"][i]
            seq_len = int(np.sum(mask))

            # Strictly left-aligned: 1s in prefix, 0s in suffix.
            assert np.all(mask[:seq_len] == 1.0)
            assert np.all(mask[seq_len:] == 0.0)
            assert np.all(hist_it[seq_len:] == 0)

            if int(ys[i]) == 1 and seq_len > 0:
                target_ts = ts_lookup[(uid, target_it)]
                for h_item in hist_it[:seq_len]:
                    assert ts_lookup[(uid, int(h_item))] < target_ts
