
"""Optimized Weighted Score Fusion using User-KNN, Item-KNN and Content-Based.

Run from project root:
    python -m src.models.hybrid_score_optimize
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import evaluate, make_eval_data
from src.models.user_knn import UserKNN
from src.models.item_knn import ItemKNN
from src.models.content_based import ContentBased


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

TEST_RESULTS = REPORTS / "hybrid_score_optimize_results.csv"

N_NEIGHBORS = 100
N_CANDIDATES = 100
TOP_K = 10

# RAM khoảng 8 GB: bắt đầu với batch nhỏ để hạn chế bộ nhớ.
BATCH_SIZE = 32

# Đã lựa chọn bằng Validation trước đó.
BEST_CONFIG = "user_060_item_030_cb_010"

BEST_WEIGHTS = {
    "user_knn": 0.6,
    "item_knn": 0.3,
    "content_based": 0.1
}


def top_sparse_score_map(score_row, item_ids, exclude, k):
    """Get top-k unseen positive scores directly from a sparse row."""

    candidates = score_row.indices
    scores = score_row.data

    if len(candidates) == 0:
        return {}

    # Only keep positive scores.
    valid = scores > 0
    candidates = candidates[valid]
    scores = scores[valid]

    if len(candidates) == 0:
        return {}

    # Remove already-owned items.
    if exclude:
        valid = ~np.isin(
            item_ids[candidates],
            list(exclude)
        )
        candidates = candidates[valid]
        scores = scores[valid]

    if len(candidates) == 0:
        return {}

    # Select top-k candidates.
    if len(candidates) > k:
        selected = np.argpartition(scores, -k)[-k:]
        candidates = candidates[selected]
        scores = scores[selected]

    # Sort descending by score, then ascending by item ID.
    order = np.lexsort(
        (item_ids[candidates], -scores)
    )

    candidates = candidates[order]
    scores = scores[order]

    return {
        item_ids[idx]: float(score)
        for idx, score in zip(candidates, scores)
    }


def normalize_score_map(score_map):
    """Max-normalize positive scores to [0, 1]."""

    if not score_map:
        return {}

    max_score = max(score_map.values())

    if max_score <= 0:
        return {}

    return {
        item: score / max_score
        for item, score in score_map.items()
    }


def get_batch_indices(model, users):
    """Get model user indices for a batch."""

    indices = []

    for user in users:
        idx = model.user_to_idx.get(user)
        indices.append(idx)

    return indices


def get_batch_scores(model, model_name, users):
    """Calculate sparse prediction scores for a batch of users."""

    indices = get_batch_indices(model, users)

    valid_positions = [
        pos for pos, idx in enumerate(indices)
        if idx is not None
    ]

    if not valid_positions:
        return None, valid_positions

    model_indices = np.asarray(
        [indices[pos] for pos in valid_positions],
        dtype=np.int64
    )

    if model_name == "user_knn":
        # User similarity x user-item matrix.
        scores = (
            model.user_similarity[model_indices]
            @ model.user_item
        )

    elif model_name == "item_knn":
        # User-item matrix x item similarity.
        scores = (
            model.user_item[model_indices]
            @ model.item_similarity
        )

    elif model_name == "content_based":
        # User profiles x item TF-IDF transpose.
        scores = (
            model.user_profiles[model_indices]
            @ model.item_tfidf.T
        )

    else:
        raise ValueError(f"Unknown model: {model_name}")

    return scores.tocsr(), valid_positions


def combine_score_maps(score_maps, weights, k=TOP_K):
    """Combine normalized scores using Weighted Score Fusion."""

    candidates = set()

    for scores in score_maps.values():
        candidates.update(scores.keys())

    if not candidates:
        return []

    final_scores = {}

    for item in candidates:
        score = 0.0

        for model_name, weight in weights.items():
            score += (
                weight
                * score_maps[model_name].get(item, 0.0)
            )

        final_scores[item] = score

    ranked = sorted(
        final_scores.items(),
        key=lambda x: (-x[1], x[0])
    )

    return [
        item
        for item, score in ranked[:k]
    ]


def build_recommendation_cache(
    models,
    exclude_by_user,
    weights
):
    """Generate recommendations using sparse batch multiplication."""

    users = list(exclude_by_user.keys())
    total = len(users)

    cache = {}

    model_names = (
        "user_knn",
        "item_knn",
        "content_based"
    )

    print(f"Generating recommendations for {total:,} users...")
    print(f"Batch size: {BATCH_SIZE}")

    for start in range(0, total, BATCH_SIZE):

        batch_users = users[start:start + BATCH_SIZE]

        # Each user has one score map per model.
        batch_score_maps = {
            user: {
                name: {}
                for name in model_names
            }
            for user in batch_users
        }

        # Process one model at a time to reduce peak memory.
        for model_name in model_names:

            model = models[model_name]

            score_matrix, valid_positions = get_batch_scores(
                model,
                model_name,
                batch_users
            )

            if score_matrix is None:
                continue

            item_ids = model.item_ids

            for row_idx, batch_pos in enumerate(valid_positions):

                user = batch_users[batch_pos]
                exclude = exclude_by_user[user]

                score_map = top_sparse_score_map(
                    score_matrix.getrow(row_idx),
                    item_ids,
                    exclude,
                    N_CANDIDATES
                )

                batch_score_maps[user][model_name] = (
                    normalize_score_map(score_map)
                )

            # Release the batch score matrix before processing
            # the next model.
            del score_matrix

        # Combine three models for each user.
        for user in batch_users:

            cache[user] = combine_score_maps(
                batch_score_maps[user],
                weights,
                TOP_K
            )

        done = min(start + len(batch_users), total)

        print(
            f"  Processed {done:,}/{total:,} users "
            f"({done / total:.1%})"
        )

    return cache


def evaluate_cache(cache, eval_data):
    """Evaluate precomputed recommendations."""

    def recommend_fn(user, exclude, k):
        return cache.get(user, [])[:k]

    return evaluate(
        recommend_fn,
        eval_data,
        k=TOP_K
    )


def main():

    print("Loading processed data...")

    train, val, test = (
        pd.read_parquet(PROCESSED / f"{name}.parquet")
        for name in ("train", "val", "test")
    )

    print(f"Train interactions: {len(train):,}")
    print(f"Validation interactions: {len(val):,}")
    print(f"Test interactions: {len(test):,}")

    # --------------------------------------------------
    # 1. Combine Train + Validation
    # --------------------------------------------------

    print("\nCombining train and validation...")

    train_val = pd.concat(
        [train, val],
        ignore_index=True
    )

    print(f"Train + Validation: {len(train_val):,} interactions")

    # --------------------------------------------------
    # 2. Refit all models
    # --------------------------------------------------

    print("\nFitting User-KNN...")

    user_model = UserKNN(
        n_neighbors=N_NEIGHBORS
    )
    user_model.fit(train_val)

    print("\nFitting Item-KNN...")

    item_model = ItemKNN(
        n_neighbors=N_NEIGHBORS
    )
    item_model.fit(train_val)

    print("\nFitting Content-Based...")

    content_model = ContentBased(
        batch_size=BATCH_SIZE
    )
    content_model.fit(train_val)

    models = {
        "user_knn": user_model,
        "item_knn": item_model,
        "content_based": content_model
    }

    # --------------------------------------------------
    # 3. Prepare Test data
    # --------------------------------------------------

    print("\nPreparing test data...")

    test_data_all = make_eval_data(
        train,
        val,
        test,
        which="test",
        only_played=False
    )

    test_data_played = make_eval_data(
        train,
        val,
        test,
        which="test",
        only_played=True
    )

    # --------------------------------------------------
    # 4. Generate recommendations
    # --------------------------------------------------

    print("\nSelected configuration:")
    print(f"  Config: {BEST_CONFIG}")
    print(f"  Weights: {BEST_WEIGHTS}")

    print("\nGenerating test recommendations...")

    test_cache = build_recommendation_cache(
        models,
        test_data_all["exclude"],
        BEST_WEIGHTS
    )

    # --------------------------------------------------
    # 5. Evaluate Test
    # --------------------------------------------------

    test_rows = []

    for answer, eval_data in [
        ("all games", test_data_all),
        ("played games only", test_data_played)
    ]:

        print(f"\nEvaluating test: {answer}")

        result = evaluate_cache(
            test_cache,
            eval_data
        )

        test_rows.append({
            "model": "Hybrid Weighted Score Fusion",
            "config": BEST_CONFIG,
            "weights": str(BEST_WEIGHTS),
            "answer": answer,
            **result
        })

        print(
            "  "
            + " | ".join(
                f"{metric}: {result[metric]:.6f}"
                for metric in (
                    "precision",
                    "recall",
                    "ndcg",
                    "hit_rate",
                    "coverage"
                )
            )
        )

        print(f"  Users: {result['n_users']:,}")

    # --------------------------------------------------
    # 6. Save results
    # --------------------------------------------------

    REPORTS.mkdir(
        parents=True,
        exist_ok=True
    )

    pd.DataFrame(test_rows).to_csv(
        TEST_RESULTS,
        index=False
    )

    print("\nSaved results:")
    print(f"  {TEST_RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
