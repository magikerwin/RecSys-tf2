# Wide & Deep Learning (tf2)

Unofficial implementation of *Wide & Deep Learning for Recommender Systems* (Cheng et al., DLRS 2016) in TensorFlow 2.16+ / Keras 3.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/magikerwin/RecSys-tf2/blob/main/Wide_and_Deep/Wide_and_Deep_tf2.ipynb)

## Overview

Wide & Deep jointly trains a **memorization** tower (linear weights over sparse features and explicit pairwise cross-product interactions) alongside a **generalization** tower (dense embeddings fed into a ReLU MLP):

```text
Wide branch:  w_lin · x + w_cross · [user×genre, age×genre, occ×genre, gender×genre] + b
Deep branch:  MLP([Emb(user), Emb(item), Emb(genre), Emb(gender), Emb(age), Emb(occ), year])
Output (CTR): σ(logit_wide + logit_deep)
Output (1–5): 1 + 4 · σ(logit_wide + logit_deep)
```

![Wide & Deep Spectrum](./images/Figure1.JPG)

## Key Fixes vs. 2021 Version

- **Feature/target alignment:** Uses a single `np.random.default_rng(seed).permutation(N)` index applied to both features and targets (fixing the old bug that paired unshuffled features with shuffled labels).
- **Zero data leakage:** Replaces no-op `dataset.skip()` calls with explicit disjoint index slices (`70 / 15 / 15`).
- **True Wide branch:** Adds 1-D linear embeddings and explicit Cartesian cross-product terms rather than feeding dense embeddings into both branches.
- **Exact metrics:** Replaces `sqrt(mean(|e|))` with true RMSE and MAE on the 1–5 star scale (plus chronological ROC-AUC / HR@10 / NDCG@10 in `recsys.benchmark`).

## MovieLens-100K Results

| Task | Test Metrics | Params |
| :--- | :--- | ---: |
| Rating Prediction (`Wide_and_Deep_tf2.ipynb`, 70/15/15) | RMSE **0.9310**, MAE **0.7309** | 73,413 |
| Rating Prediction (`recsys.benchmark`) | RMSE **0.9325**, MAE **0.7323** | 73,413 |
| Chronological CTR & Top-10 Ranking (`recsys.benchmark`) | AUC **0.8532**, LogLoss **0.5964**, HR@10 **0.5560**, NDCG@10 **0.2878** | 73,413 |

![Wide & Deep Training and Validation RMSE](./images/train_val_rmse.png)

## Requirements

```sh
pip install -r requirements.txt
```

## References

- [Wide & Deep Learning for Recommender Systems (arXiv:1606.07792)](https://arxiv.org/abs/1606.07792)
- [MovieLens Datasets (GroupLens)](https://grouplens.org/datasets/movielens/)