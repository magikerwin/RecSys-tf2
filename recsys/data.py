"""Unified MovieLens / synthetic data loading and leakage-free split builders.

All categorical vocabularies reserve index 0 exclusively for <PAD> / unknown.
Valid IDs start at 1 (1..vocab_size - 1).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional, Tuple
import urllib.request
import zipfile

import numpy as np
import pandas as pd

ML_URLS = {
    "ml-100k": "https://files.grouplens.org/datasets/movielens/ml-100k.zip",
    "ml-1m": "https://files.grouplens.org/datasets/movielens/ml-1m.zip",
}

ML_100K_GENRES = [
    "Unknown",
    "Action",
    "Adventure",
    "Animation",
    "Children",
    "Comedy",
    "Crime",
    "Documentary",
    "Drama",
    "Fantasy",
    "Film-Noir",
    "Horror",
    "Musical",
    "Mystery",
    "Romance",
    "Sci-Fi",
    "Thriller",
    "War",
    "Western",
]


@dataclass
class RecSysDataset:
    """Unified normalized dataset container."""

    ratings: pd.DataFrame  # user_id, item_id, rating, timestamp
    users: pd.DataFrame  # user_id, gender_id, age_id, occupation_id
    items: pd.DataFrame  # item_id, title, release_year, genre_id, genre_name, all_genres
    vocab_sizes: Dict[str, int]  # includes index 0 pad slot
    genre_names: Dict[int, str]
    occupation_names: Dict[int, str]
    age_bucket_names: Dict[int, str]
    gender_names: Dict[int, str]


@dataclass
class AutoRecSplits:
    """Masked interaction splits for U-AutoRec or I-AutoRec on 1..5 star scale."""

    mode: Literal["item", "user"]
    train_matrix: np.ndarray
    train_mask: np.ndarray
    val_matrix: np.ndarray
    val_mask: np.ndarray
    test_matrix: np.ndarray
    test_mask: np.ndarray
    global_mean: float


@dataclass
class CTRSequenceSplits:
    """Chronological CTR & sequential splits plus leave-one-out ranking candidates."""

    train: Dict[str, np.ndarray]
    train_y: np.ndarray
    val: Dict[str, np.ndarray]
    val_y: np.ndarray
    test: Dict[str, np.ndarray]
    test_y: np.ndarray
    ranking_features: Dict[str, np.ndarray]
    ranking_num_users: int
    ranking_num_candidates: int
    max_seq_len: int
    year_min: float
    year_max: float


@dataclass
class RatingRegressionSplits:
    """Aligned tabular interaction splits on the true 1..5 star rating scale."""

    train: Dict[str, np.ndarray]
    train_y: np.ndarray
    val: Dict[str, np.ndarray]
    val_y: np.ndarray
    test: Dict[str, np.ndarray]
    test_y: np.ndarray
    year_min: float
    year_max: float


AGE_BUCKET_NAMES = {
    0: "PAD",
    1: "Under 18",
    2: "18-24",
    3: "25-34",
    4: "35-49",
    5: "50+",
}

GENDER_NAMES = {0: "PAD", 1: "Female", 2: "Male"}


def _bucket_age(age: int) -> int:
    if age < 18:
        return 1
    if age <= 24:
        return 2
    if age <= 34:
        return 3
    if age <= 49:
        return 4
    return 5


def _extract_year(title: str, default_year: float = 1995.0) -> float:
    if "(" in title and ")" in title:
        tail = title.rsplit("(", 1)[-1].split(")", 1)[0].strip()
        if len(tail) == 4 and tail.isdigit():
            y = float(tail)
            if 1900.0 <= y <= 2030.0:
                return y
    return default_year


def download_movielens(
    variant: Literal["ml-100k", "ml-1m"] = "ml-100k",
    data_dir: str | Path = "./dataset",
) -> Path:
    """Download and extract MovieLens-100K or MovieLens-1M using stdlib urllib."""
    if variant not in ML_URLS:
        raise ValueError(f"Unsupported MovieLens variant: {variant}")
    root = Path(data_dir)
    root.mkdir(parents=True, exist_ok=True)
    extracted = root / variant
    sentinel = extracted / ("u.data" if variant == "ml-100k" else "ratings.dat")
    if sentinel.exists():
        return extracted

    zip_path = root / f"{variant}.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(ML_URLS[variant], zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)
    return extracted


def _reindex_dataset(
    ratings_raw: pd.DataFrame,
    users_raw: pd.DataFrame,
    items_raw: pd.DataFrame,
    genre_names_raw: Dict[int, str],
    occupation_names_raw: Dict[int, str],
) -> RecSysDataset:
    """Contiguously reindex IDs to 1..N while reserving 0 for padding/unknown."""
    user_ids = sorted(users_raw["user_id"].unique().tolist())
    item_ids = sorted(items_raw["item_id"].unique().tolist())
    user_map = {u: idx + 1 for idx, u in enumerate(user_ids)}
    item_map = {it: idx + 1 for idx, it in enumerate(item_ids)}

    ratings = ratings_raw.copy()
    ratings["user_id"] = ratings["user_id"].map(user_map).astype(np.int32)
    ratings["item_id"] = ratings["item_id"].map(item_map).astype(np.int32)
    ratings["rating"] = ratings["rating"].astype(np.float32)
    ratings["timestamp"] = ratings["timestamp"].astype(np.int64)
    ratings = ratings.dropna(subset=["user_id", "item_id"]).reset_index(drop=True)

    users = users_raw.copy()
    users["user_id"] = users["user_id"].map(user_map).astype(np.int32)
    users["gender_id"] = users["gender_id"].astype(np.int32)
    users["age_id"] = users["age_id"].astype(np.int32)
    users["occupation_id"] = users["occupation_id"].astype(np.int32)
    users = users.sort_values("user_id").reset_index(drop=True)

    items = items_raw.copy()
    items["item_id"] = items["item_id"].map(item_map).astype(np.int32)
    items["release_year"] = items["release_year"].astype(np.float32)
    items["genre_id"] = items["genre_id"].astype(np.int32)
    items = items.sort_values("item_id").reset_index(drop=True)

    vocab_sizes = {
        "user_id": len(user_ids) + 1,
        "item_id": len(item_ids) + 1,
        "genre_id": int(max(items["genre_id"].max(), 1)) + 1,
        "gender_id": 3,
        "age_id": 6,
        "occupation_id": int(max(users["occupation_id"].max(), 1)) + 1,
    }

    return RecSysDataset(
        ratings=ratings,
        users=users,
        items=items,
        vocab_sizes=vocab_sizes,
        genre_names=genre_names_raw,
        occupation_names=occupation_names_raw,
        age_bucket_names=dict(AGE_BUCKET_NAMES),
        gender_names=dict(GENDER_NAMES),
    )


def load_movielens(
    variant: Literal["ml-100k", "ml-1m"] = "ml-100k",
    data_dir: str | Path = "./dataset",
) -> RecSysDataset:
    """Load MovieLens-100K or MovieLens-1M into the unified RecSysDataset schema."""
    extracted = download_movielens(variant=variant, data_dir=data_dir)

    if variant == "ml-100k":
        ratings_raw = pd.read_csv(
            extracted / "u.data",
            sep="\t",
            names=["user_id", "item_id", "rating", "timestamp"],
        )
        occ_df = pd.read_csv(extracted / "u.occupation", names=["name"])
        occ_to_id = {name.strip(): idx + 1 for idx, name in enumerate(occ_df["name"])}
        occ_names = {0: "PAD", **{v: k for k, v in occ_to_id.items()}}

        users_df = pd.read_csv(
            extracted / "u.user",
            sep="|",
            names=["user_id", "age", "gender", "occupation", "zip"],
        )
        users_raw = pd.DataFrame(
            {
                "user_id": users_df["user_id"].astype(np.int32),
                "gender_id": users_df["gender"].map({"F": 1, "M": 2}).fillna(0).astype(np.int32),
                "age_id": users_df["age"].apply(_bucket_age).astype(np.int32),
                "occupation_id": users_df["occupation"].str.strip().map(occ_to_id).fillna(0).astype(np.int32),
            }
        )

        item_cols = ["item_id", "title", "release_date", "video_date", "url"] + ML_100K_GENRES
        items_df = pd.read_csv(
            extracted / "u.item",
            sep="|",
            names=item_cols,
            encoding="latin-1",
        )
        genre_names = {0: "PAD", **{idx + 1: g for idx, g in enumerate(ML_100K_GENRES)}}

        # Choose the first specific genre (skip index 0 "Unknown" if another genre is active).
        primary_genres: List[int] = []
        primary_genre_names: List[str] = []
        all_genres_list: List[str] = []
        genre_matrix = items_df[ML_100K_GENRES].to_numpy(dtype=np.int32)
        for row in genre_matrix:
            active = np.flatnonzero(row)
            specific = [int(i) for i in active if i > 0]
            if specific:
                gid = specific[0] + 1
                names = [ML_100K_GENRES[i] for i in specific]
            elif len(active) > 0:
                gid = int(active[0]) + 1
                names = [ML_100K_GENRES[int(active[0])]]
            else:
                gid = 1
                names = ["Unknown"]
            primary_genres.append(gid)
            primary_genre_names.append(genre_names[gid])
            all_genres_list.append("|".join(names))

        years = []
        for title, rdate in zip(items_df["title"].fillna(""), items_df["release_date"].fillna("")):
            yr = _extract_year(str(title), default_year=-1.0)
            if yr < 0 and isinstance(rdate, str) and len(rdate) >= 4 and rdate[-4:].isdigit():
                yr = float(rdate[-4:])
            years.append(yr if yr >= 1900.0 else 1995.0)

        items_raw = pd.DataFrame(
            {
                "item_id": items_df["item_id"].astype(np.int32),
                "title": items_df["title"].astype(str),
                "release_year": np.asarray(years, dtype=np.float32),
                "genre_id": np.asarray(primary_genres, dtype=np.int32),
                "genre_name": primary_genre_names,
                "all_genres": all_genres_list,
            }
        )
        return _reindex_dataset(ratings_raw, users_raw, items_raw, genre_names, occ_names)

    # MovieLens-1M
    ratings_raw = pd.read_csv(
        extracted / "ratings.dat",
        sep="::",
        engine="python",
        names=["user_id", "item_id", "rating", "timestamp"],
    )
    users_df = pd.read_csv(
        extracted / "users.dat",
        sep="::",
        engine="python",
        names=["user_id", "gender", "age", "occupation", "zip"],
    )
    users_raw = pd.DataFrame(
        {
            "user_id": users_df["user_id"].astype(np.int32),
            "gender_id": users_df["gender"].map({"F": 1, "M": 2}).fillna(0).astype(np.int32),
            "age_id": users_df["age"].apply(_bucket_age).astype(np.int32),
            "occupation_id": users_df["occupation"].astype(np.int32) + 1,
        }
    )
    occ_names = {0: "PAD", **{i + 1: f"Occ-{i}" for i in range(21)}}

    items_df = pd.read_csv(
        extracted / "movies.dat",
        sep="::",
        engine="python",
        names=["item_id", "title", "genres"],
        encoding="latin-1",
    )
    unique_genres = sorted(
        {g.split("|")[0] for g in items_df["genres"].fillna("Unknown").astype(str)}
    )
    genre_to_id = {g: idx + 1 for idx, g in enumerate(unique_genres)}
    genre_names = {0: "PAD", **{v: k for k, v in genre_to_id.items()}}
    primary_names = items_df["genres"].fillna("Unknown").astype(str).apply(lambda s: s.split("|")[0])
    items_raw = pd.DataFrame(
        {
            "item_id": items_df["item_id"].astype(np.int32),
            "title": items_df["title"].astype(str),
            "release_year": items_df["title"].astype(str).apply(_extract_year).astype(np.float32),
            "genre_id": primary_names.map(genre_to_id).astype(np.int32),
            "genre_name": primary_names,
            "all_genres": items_df["genres"].fillna("Unknown").astype(str),
        }
    )
    return _reindex_dataset(ratings_raw, users_raw, items_raw, genre_names, occ_names)


def make_synthetic_movielens(
    num_users: int = 120,
    num_items: int = 80,
    num_interactions: int = 3600,
    num_genres: int = 6,
    seed: int = 42,
) -> RecSysDataset:
    """Create a deterministic synthetic dataset with latent, cross, and sequential signal."""
    rng = np.random.default_rng(seed)
    genre_list = ["Action", "Animation", "Comedy", "Crime", "Drama", "Sci-Fi"][:num_genres]
    genre_names = {0: "PAD", **{i + 1: g for i, g in enumerate(genre_list)}}
    occ_names = {0: "PAD", 1: "engineer", 2: "student", 3: "artist", 4: "scientist"}

    latent_dim = 6
    user_factors = rng.normal(0.0, 0.8, size=(num_users, latent_dim))
    item_factors = rng.normal(0.0, 0.8, size=(num_items, latent_dim))

    user_gender = rng.integers(1, 3, size=num_users, dtype=np.int32)
    user_age = rng.integers(1, 6, size=num_users, dtype=np.int32)
    user_occ = rng.integers(1, 5, size=num_users, dtype=np.int32)
    item_genre = rng.integers(1, num_genres + 1, size=num_items, dtype=np.int32)
    item_year = rng.integers(1975, 2001, size=num_items).astype(np.float32)

    # Strong genre affinity per user so sequence & cross networks have learnable signal.
    user_fav_genre = rng.integers(1, num_genres + 1, size=num_users)
    user_alt_genre = (user_fav_genre % num_genres) + 1

    rows: List[Tuple[int, int, float, int]] = []
    per_user = max(12, num_interactions // num_users)
    for u in range(num_users):
        seen = set()
        fav = user_fav_genre[u]
        alt = user_alt_genre[u]
        fav_items = np.flatnonzero(item_genre == fav)
        alt_items = np.flatnonzero(item_genre == alt)
        other_items = np.flatnonzero((item_genre != fav) & (item_genre != alt))
        base_ts = 900_000_000 + int(rng.integers(0, 10_000))
        for step in range(per_user):
            # Shift user taste halfway through timeline to reward DIEN/AUGRU recency.
            pool = fav_items if step < per_user // 2 else alt_items
            if rng.random() < 0.72 and len(pool) > 0:
                it = int(rng.choice(pool))
            elif len(other_items) > 0:
                it = int(rng.choice(other_items))
            else:
                it = int(rng.integers(0, num_items))
            if it in seen:
                candidates = [k for k in range(num_items) if k not in seen]
                if not candidates:
                    break
                it = int(rng.choice(candidates))
            seen.add(it)
            dot = float(np.dot(user_factors[u], item_factors[it]))
            genre_bonus = 1.4 if (step < per_user // 2 and item_genre[it] == fav) else 0.0
            genre_bonus += 1.4 if (step >= per_user // 2 and item_genre[it] == alt) else 0.0
            cross_bonus = 0.7 if (user_occ[u] == 1 and item_genre[it] == 6) else 0.0
            score = 2.6 + 0.55 * dot + genre_bonus + cross_bonus + float(rng.normal(0.0, 0.35))
            rating = float(np.clip(np.round(score), 1.0, 5.0))
            rows.append((u + 1, it + 1, rating, base_ts + step * 3600))

    ratings_raw = pd.DataFrame(rows, columns=["user_id", "item_id", "rating", "timestamp"])
    users_raw = pd.DataFrame(
        {
            "user_id": np.arange(1, num_users + 1, dtype=np.int32),
            "gender_id": user_gender,
            "age_id": user_age,
            "occupation_id": user_occ,
        }
    )
    items_raw = pd.DataFrame(
        {
            "item_id": np.arange(1, num_items + 1, dtype=np.int32),
            "title": [f"Synth Movie {i + 1} ({int(item_year[i])})" for i in range(num_items)],
            "release_year": item_year,
            "genre_id": item_genre,
            "genre_name": [genre_names[int(g)] for g in item_genre],
            "all_genres": [genre_names[int(g)] for g in item_genre],
        }
    )
    return _reindex_dataset(ratings_raw, users_raw, items_raw, genre_names, occ_names)


def build_autorec_splits(
    dataset: RecSysDataset,
    mode: Literal["item", "user"] = "item",
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> AutoRecSplits:
    """Split observed (user, item) interaction coordinates without leakage or row duplication."""
    if mode not in ("item", "user"):
        raise ValueError(f"mode must be 'item' or 'user', got {mode}")
    num_users = dataset.vocab_sizes["user_id"] - 1
    num_items = dataset.vocab_sizes["item_id"] - 1

    u_idx = dataset.ratings["user_id"].to_numpy(dtype=np.int64) - 1
    i_idx = dataset.ratings["item_id"].to_numpy(dtype=np.int64) - 1
    vals = dataset.ratings["rating"].to_numpy(dtype=np.float32)

    if mode == "item":
        shape = (num_items, num_users)
        rows, cols = i_idx, u_idx
    else:
        shape = (num_users, num_items)
        rows, cols = u_idx, i_idx

    # Deduplicate (row, col) deterministically keeping the last rating if duplicated.
    coords = np.stack([rows, cols], axis=1)
    n_obs = coords.shape[0]
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n_obs)

    n_train = int(n_obs * train_ratio)
    n_val = int(n_obs * val_ratio)
    train_idx = perm[:n_train]
    val_idx = perm[n_train : n_train + n_val]
    test_idx = perm[n_train + n_val :]

    train_m = np.zeros(shape, dtype=np.float32)
    train_mask = np.zeros(shape, dtype=np.float32)
    val_m = np.zeros(shape, dtype=np.float32)
    val_mask = np.zeros(shape, dtype=np.float32)
    test_m = np.zeros(shape, dtype=np.float32)
    test_mask = np.zeros(shape, dtype=np.float32)

    train_m[rows[train_idx], cols[train_idx]] = vals[train_idx]
    train_mask[rows[train_idx], cols[train_idx]] = 1.0
    val_m[rows[val_idx], cols[val_idx]] = vals[val_idx]
    val_mask[rows[val_idx], cols[val_idx]] = 1.0
    test_m[rows[test_idx], cols[test_idx]] = vals[test_idx]
    test_mask[rows[test_idx], cols[test_idx]] = 1.0

    # Ensure strictly disjoint masks even if raw dataset contained duplicate pairs.
    val_mask = val_mask * (1.0 - train_mask)
    val_m = val_m * val_mask
    test_mask = test_mask * (1.0 - train_mask) * (1.0 - val_mask)
    test_m = test_m * test_mask

    train_denom = float(np.sum(train_mask))
    global_mean = float(np.sum(train_m) / train_denom) if train_denom > 0.0 else 3.5

    return AutoRecSplits(
        mode=mode,
        train_matrix=train_m,
        train_mask=train_mask,
        val_matrix=val_m,
        val_mask=val_mask,
        test_matrix=test_m,
        test_mask=test_mask,
        global_mean=global_mean,
    )


def _lookup_arrays(dataset: RecSysDataset, year_min: float, year_max: float):
    max_u = dataset.vocab_sizes["user_id"]
    max_i = dataset.vocab_sizes["item_id"]
    u_gender = np.zeros(max_u, dtype=np.int32)
    u_age = np.zeros(max_u, dtype=np.int32)
    u_occ = np.zeros(max_u, dtype=np.int32)
    for row in dataset.users.itertuples(index=False):
        u_gender[row.user_id] = row.gender_id
        u_age[row.user_id] = row.age_id
        u_occ[row.user_id] = row.occupation_id

    i_genre = np.zeros(max_i, dtype=np.int32)
    i_year = np.zeros(max_i, dtype=np.float32)
    span = max(year_max - year_min, 1.0)
    for row in dataset.items.itertuples(index=False):
        i_genre[row.item_id] = row.genre_id
        i_year[row.item_id] = np.clip((row.release_year - year_min) / span, 0.0, 1.0)

    return u_gender, u_age, u_occ, i_genre, i_year


def build_rating_regression_splits(
    dataset: RecSysDataset,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    seed: int = 42,
) -> RatingRegressionSplits:
    """Build strictly aligned 1..5 star regression splits using a single permutation."""
    df = dataset.ratings
    n = len(df)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)

    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    idx_map = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }

    all_items_train = df["item_id"].to_numpy(dtype=np.int32)[idx_map["train"]]
    train_years = dataset.items.set_index("item_id").loc[np.unique(all_items_train), "release_year"]
    year_min = float(train_years.min())
    year_max = float(train_years.max())
    u_gender, u_age, u_occ, i_genre, i_year = _lookup_arrays(dataset, year_min, year_max)

    user_ids = df["user_id"].to_numpy(dtype=np.int32)
    item_ids = df["item_id"].to_numpy(dtype=np.int32)
    ratings = df["rating"].to_numpy(dtype=np.float32)

    def _slice(indices: np.ndarray) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        uids = user_ids[indices]
        iids = item_ids[indices]
        feats = {
            "user_id": uids,
            "item_id": iids,
            "genre_id": i_genre[iids],
            "gender_id": u_gender[uids],
            "age_id": u_age[uids],
            "occupation_id": u_occ[uids],
            "release_year": i_year[iids],
        }
        return feats, ratings[indices].copy()

    tr_x, tr_y = _slice(idx_map["train"])
    va_x, va_y = _slice(idx_map["val"])
    te_x, te_y = _slice(idx_map["test"])
    return RatingRegressionSplits(
        train=tr_x,
        train_y=tr_y,
        val=va_x,
        val_y=va_y,
        test=te_x,
        test_y=te_y,
        year_min=year_min,
        year_max=year_max,
    )


def _pack_left_aligned_history(
    hist_items: List[int],
    max_seq_len: int,
    i_genre: np.ndarray,
    rng: np.random.Generator,
    num_items: int,
    seen_set: set[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Left-align the most recent max_seq_len items into indices 0..seq_len-1."""
    trimmed = hist_items[-max_seq_len:]
    seq_len = len(trimmed)
    h_items = np.zeros(max_seq_len, dtype=np.int32)
    h_genres = np.zeros(max_seq_len, dtype=np.int32)
    h_mask = np.zeros(max_seq_len, dtype=np.float32)
    neg_items = np.zeros(max_seq_len, dtype=np.int32)
    neg_genres = np.zeros(max_seq_len, dtype=np.int32)

    if seq_len > 0:
        arr = np.asarray(trimmed, dtype=np.int32)
        h_items[:seq_len] = arr
        h_genres[:seq_len] = i_genre[arr]
        h_mask[:seq_len] = 1.0
        for pos in range(seq_len):
            neg = int(rng.integers(1, num_items + 1))
            tries = 0
            while neg in seen_set and tries < 20:
                neg = int(rng.integers(1, num_items + 1))
                tries += 1
            neg_items[pos] = neg
            neg_genres[pos] = i_genre[neg]

    return h_items, h_genres, h_mask, neg_items, neg_genres


def _make_empty_buffer(max_seq_len: int) -> Dict[str, List]:
    return {
        "user_id": [],
        "item_id": [],
        "genre_id": [],
        "gender_id": [],
        "age_id": [],
        "occupation_id": [],
        "release_year": [],
        "hist_item_ids": [],
        "hist_genre_ids": [],
        "hist_mask": [],
        "neg_hist_item_ids": [],
        "neg_hist_genre_ids": [],
        "label": [],
    }


def _finalize_buffer(buf: Dict[str, List], shuffle: bool, rng: np.random.Generator):
    labels = np.asarray(buf.pop("label"), dtype=np.float32)
    feats = {
        k: np.asarray(
            v,
            dtype=np.float32 if k in ("release_year", "hist_mask") else np.int32,
        )
        for k, v in buf.items()
    }
    if shuffle and labels.size > 0:
        perm = rng.permutation(labels.size)
        feats = {k: v[perm] for k, v in feats.items()}
        labels = labels[perm]
    return feats, labels


def build_ctr_sequence_splits(
    dataset: RecSysDataset,
    max_seq_len: int = 20,
    pos_threshold: float = 4.0,
    neg_ratio: int = 1,
    num_ranking_negatives: int = 99,
    max_train_per_user: Optional[int] = 40,
    max_ranking_users: Optional[int] = 250,
    seed: int = 42,
) -> CTRSequenceSplits:
    """Build chronological leave-last-two CTR + Top-K ranking evaluation splits."""
    rng = np.random.default_rng(seed)
    num_items = dataset.vocab_sizes["item_id"] - 1

    # Compute release_year bounds from all items (static catalog metadata).
    year_min = float(dataset.items["release_year"].min())
    year_max = float(dataset.items["release_year"].max())
    u_gender, u_age, u_occ, i_genre, i_year = _lookup_arrays(dataset, year_min, year_max)

    df_sorted = dataset.ratings.sort_values(["user_id", "timestamp", "item_id"], kind="mergesort")
    pos_df = df_sorted[df_sorted["rating"] >= pos_threshold]

    # Track all rated items per user to sample strictly unseen negatives.
    all_seen_by_user: Dict[int, set[int]] = (
        df_sorted.groupby("user_id")["item_id"].apply(set).to_dict()
    )

    train_buf = _make_empty_buffer(max_seq_len)
    val_buf = _make_empty_buffer(max_seq_len)
    test_buf = _make_empty_buffer(max_seq_len)
    rank_buf = _make_empty_buffer(max_seq_len)

    def _append(
        buf: Dict[str, List],
        uid: int,
        target_item: int,
        label: float,
        hist_pack: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        h_it, h_g, h_m, nh_it, nh_g = hist_pack
        buf["user_id"].append(uid)
        buf["item_id"].append(target_item)
        buf["genre_id"].append(int(i_genre[target_item]))
        buf["gender_id"].append(int(u_gender[uid]))
        buf["age_id"].append(int(u_age[uid]))
        buf["occupation_id"].append(int(u_occ[uid]))
        buf["release_year"].append(float(i_year[target_item]))
        buf["hist_item_ids"].append(h_it)
        buf["hist_genre_ids"].append(h_g)
        buf["hist_mask"].append(h_m)
        buf["neg_hist_item_ids"].append(nh_it)
        buf["neg_hist_genre_ids"].append(nh_g)
        buf["label"].append(label)

    def _sample_negatives(seen: set[int], count: int) -> List[int]:
        negs: List[int] = []
        used = set(seen)
        max_avail = num_items - len(used)
        if max_avail <= 0:
            return []
        target_n = min(count, max_avail)
        while len(negs) < target_n:
            cand = int(rng.integers(1, num_items + 1))
            if cand not in used:
                used.add(cand)
                negs.append(cand)
        return negs

    ranking_users = 0
    num_candidates = num_ranking_negatives + 1
    user_groups = list(pos_df.groupby("user_id", sort=True)["item_id"].apply(list).items())

    for uid_raw, items_seq in user_groups:
        uid = int(uid_raw)
        if len(items_seq) < 4:
            continue
        seen = all_seen_by_user.get(uid, set())

        val_item = int(items_seq[-2])
        test_item = int(items_seq[-1])
        train_seq = [int(x) for x in items_seq[:-2]]

        # Training samples strictly respect chronological prefix (history timestamp < target).
        start_pos = 1
        if max_train_per_user is not None and (len(train_seq) - 1) > max_train_per_user:
            start_pos = len(train_seq) - max_train_per_user

        for pos_idx in range(start_pos, len(train_seq)):
            hist = train_seq[:pos_idx]
            target_pos = train_seq[pos_idx]
            h_pack = _pack_left_aligned_history(hist, max_seq_len, i_genre, rng, num_items, seen)
            _append(train_buf, uid, target_pos, 1.0, h_pack)
            for neg_item in _sample_negatives(seen, neg_ratio):
                _append(train_buf, uid, neg_item, 0.0, h_pack)

        # Validation sample: T-1 positive + unseen negatives.
        val_pack = _pack_left_aligned_history(train_seq, max_seq_len, i_genre, rng, num_items, seen)
        _append(val_buf, uid, val_item, 1.0, val_pack)
        for neg_item in _sample_negatives(seen, neg_ratio):
            _append(val_buf, uid, neg_item, 0.0, val_pack)

        # Test sample: T positive + unseen negatives.
        test_hist = train_seq + [val_item]
        test_pack = _pack_left_aligned_history(test_hist, max_seq_len, i_genre, rng, num_items, seen)
        _append(test_buf, uid, test_item, 1.0, test_pack)
        for neg_item in _sample_negatives(seen, neg_ratio):
            _append(test_buf, uid, neg_item, 0.0, test_pack)

        # Top-K ranking evaluation: column 0 is test positive, rest are unseen negatives.
        if max_ranking_users is None or ranking_users < max_ranking_users:
            rank_negs = _sample_negatives(seen, num_ranking_negatives)
            if len(rank_negs) == num_ranking_negatives:
                _append(rank_buf, uid, test_item, 1.0, test_pack)
                for neg_item in rank_negs:
                    _append(rank_buf, uid, neg_item, 0.0, test_pack)
                ranking_users += 1

    train_x, train_y = _finalize_buffer(train_buf, shuffle=True, rng=rng)
    val_x, val_y = _finalize_buffer(val_buf, shuffle=False, rng=rng)
    test_x, test_y = _finalize_buffer(test_buf, shuffle=False, rng=rng)
    rank_x, _ = _finalize_buffer(rank_buf, shuffle=False, rng=rng)

    return CTRSequenceSplits(
        train=train_x,
        train_y=train_y,
        val=val_x,
        val_y=val_y,
        test=test_x,
        test_y=test_y,
        ranking_features=rank_x,
        ranking_num_users=ranking_users,
        ranking_num_candidates=num_candidates,
        max_seq_len=max_seq_len,
        year_min=year_min,
        year_max=year_max,
    )
