# <img src="assets/logo.svg" width="28" height="28" align="absmiddle" alt="RecSys-tf2" /> Recommender System Algorithms in TensorFlow 2

[![CI](https://github.com/magikerwin/RecSys-tf2/actions/workflows/ci.yml/badge.svg)](https://github.com/magikerwin/RecSys-tf2/actions/workflows/ci.yml)

> Unofficial TensorFlow 2.16+ / Keras 3 implementations of six classic recommender architectures—from masked collaborative autoencoders to sequential interest evolution—benchmarked on shared leakage-free MovieLens-100K splits. Explore trained DIN/DIEN attention gates, feature-cross heatmaps, and movie embeddings right in your browser!
>
> **[Launch the Live MovieLens Studio](https://magikerwin.github.io/RecSys-tf2/?v=3)** — switch between **`Lab`** (real-time browser inference on exported TF2 weights) and **[`Report`](https://magikerwin.github.io/RecSys-tf2/?v=3#report)** (failure-mode analysis, split protocols, and Pareto curves).

![Interactive MovieLens Studio Demo](./assets/web_demo.webp)

## Table of Contents

- [Algorithms](#algorithms)
- [Architecture Progression](#architecture-progression)
- [MovieLens-100K Benchmarks](#movielens-100k-benchmarks)
- [Project Structure](#project-structure)
- [Quick Start](#quick-start)
- [Key Debugging and Engineering Insights](#key-debugging-and-engineering-insights)
- [References](#references)
- [License](#license)

## Algorithms

| Algorithm | Family | Task | Key Mechanism | Module |
| :--- | :--- | :--- | :--- | :--- |
| [AutoRec (`U` / `I`)](./AutoRec/README.md) | Matrix Autoencoding | Rating (1–5★) | Masked mean-centered autoencoder with active L2 decay | [`recsys/models/autorec.py`](./recsys/models/autorec.py) |
| [Wide & Deep](./Wide_and_Deep/README.md) | Hybrid Linear + MLP | CTR & Rating | Explicit wide categorical crosses + deep embedding tower | [`recsys/models/wide_and_deep.py`](./recsys/models/wide_and_deep.py) |
| PNN (`IPNN` / `OPNN` / `PNN*`) | Explicit Feature Crossing | CTR & Ranking | All 15 unique pairwise inner & bilinear outer products | [`recsys/models/pnn.py`](./recsys/models/pnn.py) |
| DCN-v1 / DCN-v2 | Explicit Feature Crossing | CTR & Ranking | Residual vector or full-matrix bounded-degree cross layers | [`recsys/models/dcn.py`](./recsys/models/dcn.py) |
| DIN | Sequential Attention | CTR & Ranking | `Dice` activation + target-aware local activation unit | [`recsys/models/din.py`](./recsys/models/din.py) |
| DIEN | Sequential Evolution | CTR & Ranking | Interest Extractor `GRU` + auxiliary BCE loss + `AUGRU` | [`recsys/models/dien.py`](./recsys/models/dien.py) |

## Architecture Progression

![Six recommender architectures grouped by structural inductive bias](./assets/architecture_evolution.png)

```text
MovieLens-100K (943 users, 1,682 items, 100,000 ratings)
  │
  ├── Protocol A (Disjoint 80/10/10 interaction coordinates)
  │     └── U-AutoRec / I-AutoRec ──► h(r) = μ + W · σ(V · (m ⊙ (r − μ)) + b) + c
  │
  ├── Protocol B (Aligned 70/15/15 tabular regression split)
  │     └── Wide & Deep (Rating) ──► 1 + 4 · σ(w_wide · [x, crosses] + MLP(E(x)))
  │
  └── Protocol C (Chronological leave-last-two CTR + 100-candidate Top-10 ranking)
        ├── Wide & Deep / PNN / DCN-v2 ──► x_{l+1} = x₀ ⊙ (Wₗ xₗ + bₗ) + xₗ
        ├── DIN ──► vᵤ = ∑ₜ w(hₜ, q) · hₜ    (Dice MLP, masked pads)
        └── DIEN ──► GRU(hₜ) [aux loss] ──► αₜ = softmax((hₜ W_att) · q)
                                        ──► u′ₜ = αₜ · uₜ
                                        ──► sₜ = (1 − u′ₜ) ⊙ s_{t−1} + u′ₜ ⊙ s̃ₜ
```

## MovieLens-100K Benchmarks

Measured on **MovieLens-100K** (`seed=42`, `embed_dim=16`, `batch_size=256`, `epochs=8` for CTR/rating tabular models, `epochs=40` for AutoRec). All CTR models train on the exact same `53,958` chronological interactions and evaluate on `1,880` validation / `1,880` test pairs plus `250` leave-one-out ranking users (`1` positive + `99` unseen negatives each).

### Rating Prediction (1–5 Star Scale, Lower is Better)

| Model | Test RMSE | Test MAE | Params | Infer ms |
| :--- | ---: | ---: | ---: | ---: |
| U-AutoRec | 0.9483 | 0.7502 | 863,122 | 46.3 |
| **I-AutoRec** | **0.9329** | 0.7397 | 484,015 | **27.7** |
| **Wide & Deep (Rating)** | **0.9325** | **0.7323** | **73,413** | 34.5 |

### Chronological CTR & Top-10 Ranking (Higher is Better Except LogLoss)

| Model | Test AUC | LogLoss | HR@10 | NDCG@10 | Params |
| :--- | ---: | ---: | ---: | ---: | ---: |
| PNN (`IPNN`) | 0.8351 | 0.7539 | 0.5320 | 0.2734 | **52,193** |
| DCN-v2 | 0.8496 | 0.6250 | 0.5240 | 0.2869 | 79,848 |
| Wide & Deep | 0.8532 | 0.5964 | 0.5560 | 0.2878 | 73,413 |
| DIN | 0.8691 | **0.4935** | 0.6000 | 0.3312 | 57,826 |
| **DIEN** | **0.8747** | 0.5434 | **0.6160** | **0.3602** | 67,169 |

## Project Structure

```text
RecSys-tf2/
├── recsys/
│   ├── data.py              # MovieLens-100K/1M + synthetic loader & leakage-free splits
│   ├── metrics.py           # Exact RMSE, MAE, tie-aware ROC-AUC, LogLoss, HR@K, NDCG@K
│   ├── benchmark.py         # Unified CLI benchmark + parity-checked Studio JSON exporter
│   └── models/
│       ├── autorec.py       # U-AutoRec & I-AutoRec (masked centering + active L2)
│       ├── wide_and_deep.py # Sparse wide crosses + deep MLP (CTR & rating)
│       ├── pnn.py           # IPNN, OPNN, and PNN* with pairwise strength export
│       ├── dcn.py           # DCN-v1 (vector) & DCN-v2 (matrix) CrossNetwork
│       ├── din.py           # Dice activation + masked LocalActivationUnit
│       └── dien.py          # GRU extractor + auxiliary loss + custom AUGRULayer
├── tests/                   # 17 unit, masking, mathematical identity & convergence tests
├── AutoRec/                 # Standalone Colab notebook + updated docs & loss plot
├── Wide_and_Deep/           # Standalone Colab notebook + updated docs & loss plot
├── notebooks/               # Unified 6-model benchmark comparison notebook
├── web/                     # Zero-build interactive Studio (HTML/CSS/ES modules + weights)
└── assets/                  # SVG emblem, 2x architecture diagram, animated demo & JSON
```

## Quick Start

### Install & Run Tests

```bash
pip install "tensorflow-cpu>=2.16" "numpy>=1.26" "pandas>=2.1" "matplotlib>=3.8" "pytest>=8.0" "nbformat>=5.9"
pip install --no-deps -e .
pytest -v
```

### Run the Full MovieLens-100K Benchmark & Export Studio Weights

```bash
python -m recsys.benchmark --dataset ml-100k --epochs 8 --autorec-epochs 40 --output-json assets/benchmark_results.json --export-web web/data/movielens_studio.json
```

Use `--dataset synthetic --epochs 3` for a fast offline run without downloading MovieLens, or `--dataset ml-1m` for MovieLens-1M.

### Open Standalone Notebooks in Colab

- [AutoRec (`AutoRec/AutoRec_tf2.ipynb`)](https://colab.research.google.com/github/magikerwin/RecSys-tf2/blob/main/AutoRec/AutoRec_tf2.ipynb)
- [Wide & Deep (`Wide_and_Deep/Wide_and_Deep_tf2.ipynb`)](https://colab.research.google.com/github/magikerwin/RecSys-tf2/blob/main/Wide_and_Deep/Wide_and_Deep_tf2.ipynb)
- [6-Model Benchmark (`notebooks/RecSys_Benchmark_tf2.ipynb`)](https://colab.research.google.com/github/magikerwin/RecSys-tf2/blob/main/notebooks/RecSys_Benchmark_tf2.ipynb)

## Key Debugging and Engineering Insights

- **Why the 2021 notebooks stalled or leaked:** The original `Wide_and_Deep_tf2.ipynb` built features from unshuffled rows while pulling targets from shuffled rows, called `dataset.skip()` without reassigning its return value (causing 100% train/val/test overlap), and computed root-MAE instead of RMSE. The original `AutoRec_tf2.ipynb` called Python `random.shuffle()` on a 2D NumPy matrix (corrupting row views in-place) and omitted `model.losses` inside `GradientTape` (disabling L2 weight decay). All five bugs are fixed and guarded by regression tests in `tests/`.
- **Why `I-AutoRec` beats `U-AutoRec`:** MovieLens-100K has more items (`1,682`) than users (`943`), so each item vector is denser (~59 ratings/item vs. ~106 ratings/user over a smaller parameter bottleneck). Item-based autoencoding reaches **0.9329 RMSE** vs. **0.9483 RMSE** using **44% fewer parameters**.
- **Bounded-degree crosses vs. unconstrained MLPs:** Explicit wide cross tables (`Wide & Deep`) and stacked matrix crosses (`DCN-v2`) outperform pure pairwise inner products (`PNN`) on AUC (`0.8532` / `0.8496` vs. `0.8351`), capturing higher-order `user × genre × demographic` patterns without overfitting small embedding norms.
- **Why `DIEN` beats `DIN` on chronological ranking:** `DIN` treats watched history as an unordered bag weighted by candidate similarity (`0.8691` AUC, `0.3312` NDCG@10). Adding a supervised `GRU` interest extractor and `AUGRU` attentional update gate (`u′ₜ = αₜ · uₜ`) preserves temporal order and taste drift (`0.8747` AUC, `0.3602` NDCG@10 — **+8.8% relative NDCG@10**).
- **Exact browser inference parity:** Before writing `web/data/movielens_studio.json`, `recsys/benchmark.py` asserts that a plain-array reference implementation of `Dice`, Keras `GRU` (`reset_after=True`), bilinear attention, and `AUGRU` matches TensorFlow 2 outputs within `1e-4`.

## References

- Sedhain et al. (2015), *AutoRec: Autoencoders Meet Collaborative Filtering*, WWW 2015.
- Cheng et al. (2016), *Wide & Deep Learning for Recommender Systems*, DLRS 2016.
- Qu et al. (2016), *Product-based Neural Networks for User Response Prediction*, ICDM 2016.
- Wang et al. (2017 / 2021), *Deep & Cross Network for Ad Click Predictions* / *DCN V2: Improved Deep & Cross Network and Practical Lessons for Web-scale Learning to Rank Systems*.
- Zhou et al. (2018), *Deep Interest Network for Click-Through Rate Prediction*, KDD 2018.
- Zhou et al. (2019), *Deep Interest Evolution Network for Click-Through Rate Prediction*, AAAI 2019.
- [GroupLens MovieLens-100K & 1M Datasets](https://grouplens.org/datasets/movielens/)

## License

Licensed under the [MIT License](./LICENSE).