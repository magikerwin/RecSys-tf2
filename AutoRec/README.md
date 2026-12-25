# AutoRec-tf2

Unofficial implementation of *AutoRec: Autoencoders Meet Collaborative Filtering* (Sedhain et al., WWW 2015) in TensorFlow 2.16+ / Keras 3.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/magikerwin/RecSys-tf2/blob/main/AutoRec/AutoRec_tf2.ipynb)

## Overview

AutoRec reconstructs partially observed user or item rating vectors through a bottleneck autoencoder, computing squared error strictly over observed ratings (`m = 1`):

```text
x = m ⊙ (r − μ)
h(r) = μ + W · σ(V · x + b) + c
Loss = (∑ mᵢ · (h(r)ᵢ − rᵢ)²) / (∑ mᵢ) + λ · (‖V‖² + ‖W‖²)
```

![AutoRec Architecture](./images/Figure1.JPG)

## Key Fixes vs. 2021 Version

- **Disjoint interaction split:** Splits observed `(user, item)` coordinates into `80 / 10 / 10` train/val/test masks instead of holding out entire user rows or calling Python `random.shuffle()` on a 2D NumPy matrix.
- **Active L2 regularization:** Explicitly adds `tf.add_n(model.losses)` inside `tf.GradientTape` so weight decay actually updates weights.
- **True 1–5 star RMSE & MAE:** Evaluates clipped `[1, 5]` rating predictions on the original star scale rather than logging normalized MSE as `"RMSE"`.
- **Zero `wget` dependency:** Uses Python's stdlib `urllib.request` + `zipfile` for MovieLens download.

## MovieLens-100K Results

| Variant | Test RMSE (1–5★) | Test MAE | Params |
| :--- | ---: | ---: | ---: |
| U-AutoRec (user-based) | 0.9483 | 0.7502 | 863,122 |
| **I-AutoRec (item-based)** | **0.9329** | **0.7397** | **484,015** |

![I-AutoRec Training and Validation RMSE](./images/TrainValLosses.JPG)

## Requirements

```sh
pip install -r requirements.txt
```

## References

- [AutoRec: Autoencoders Meet Collaborative Filtering (WWW 2015)](http://users.cecs.anu.edu.au/~u5098633/papers/www15.pdf)
- [MovieLens Datasets (GroupLens)](https://grouplens.org/datasets/movielens/)