
"""Weighted Score Fusion using User-KNN, Item-KNN and Content-Based.

Run from project root:
    python -m src.models.hybrid_score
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

VALIDATION_RESULTS = REPORTS / "hybrid_score_validation_results.csv"
TEST_RESULTS = REPORTS / "hybrid_score_results.csv"

N_NEIGHBORS = 100
N_CANDIDATES = 100
TOP_K = 10
BATCH_SIZE = 256


# All weights sum to 1.
WEIGHT_CONFIGS = {
    "user_060_item_030_cb_010": {
        "user_knn": 0.6,
        "item_knn": 0.3,
        "content_based": 0.1
    }
}


def top_score_map(scores, item_ids, exclude, k):
    """Return {item_id: raw_score} for the top-k unseen positive scores."""

    scores = np.asarray(scores, dtype=np.float32).ravel()

    candidates = np.flatnonzero(scores > 0)

    if len(candidates) == 0:
        return {}

    if exclude:
        excluded_mask = np.isin(
            item_ids[candidates],
            list(exclude)
        )
        candidates = candidates[~excluded_mask]

    if len(candidates) == 0:
        return {}

    if len(candidates) > k:
        selected = np.argpartition(
            scores[candidates], -k
        )[-k:]
        candidates = candidates[selected]

    order = np.lexsort(
        (item_ids[candidates], -scores[candidates])
    )
    candidates = candidates[order]

    return {
        item_ids[idx]: float(scores[idx])
        for idx in candidates
    }


def get_user_knn_scores(model, user):
    """Get raw User-KNN prediction scores for one user."""

    user_idx = model.user_to_idx.get(user)

    if user_idx is None:
        return None

    neighbors = model.user_similarity.getrow(user_idx)

    if neighbors.nnz == 0:
        return None

    scores = neighbors.dot(model.user_item)

    return np.asarray(scores.toarray()).ravel()


def get_item_knn_scores(model, user):
    """Get raw Item-KNN prediction scores for one user."""

    user_idx = model.user_to_idx.get(user)

    if user_idx is None:
        return None

    history = model.user_item.getrow(user_idx)

    if history.nnz == 0:
        return None

    scores = np.zeros(
        len(model.item_ids),
        dtype=np.float32
    )

    for item_idx, weight in zip(history.indices, history.data):
        similar_games = model.item_similarity.getrow(item_idx)

        if similar_games.nnz == 0:
            continue

        np.add.at(
            scores,
            similar_games.indices,
            similar_games.data * weight
        )

    return scores


def get_content_based_scores(model, user):
    """Get raw Content-Based cosine similarity scores for one user."""

    user_idx = model.user_to_idx.get(user)

    if user_idx is None:
        return None

    profile = model.user_profiles.getrow(user_idx)

    if profile.nnz == 0:
        return None

    scores = profile.dot(model.item_tfidf.T)

    return np.asarray(scores.toarray()).ravel()


def normalize_score_map(score_map):
    """Max-normalize positive scores to the range [0, 1]."""

    if not score_map:
        return {}

    max_score = max(score_map.values())

    if max_score <= 0:
        return {}

    return {
        item: score / max_score
        for item, score in score_map.items()
    }


def recommend_for_user(models, user, exclude, weights, k=TOP_K):
    """Generate recommendations using weighted normalized scores."""

    user_scores = get_user_knn_scores(models["user_knn"], user)
    item_scores = get_item_knn_scores(models["item_knn"], user)
    content_scores = get_content_based_scores(
        models["content_based"], user
    )

    score_maps = {}

    if user_scores is not None:
        score_maps["user_knn"] = top_score_map(
            user_scores,
            models["user_knn"].item_ids,
            exclude,
            N_CANDIDATES
        )
    else:
        score_maps["user_knn"] = {}

    if item_scores is not None:
        score_maps["item_knn"] = top_score_map(
            item_scores,
            models["item_knn"].item_ids,
            exclude,
            N_CANDIDATES
        )
    else:
        score_maps["item_knn"] = {}

    if content_scores is not None:
        score_maps["content_based"] = top_score_map(
            content_scores,
            models["content_based"].item_ids,
            exclude,
            N_CANDIDATES
        )
    else:
        score_maps["content_based"] = {}

    normalized = {
        name: normalize_score_map(scores)
        for name, scores in score_maps.items()
    }

    candidates = set()

    for scores in normalized.values():
        candidates.update(scores.keys())

    if not candidates:
        return []

    final_scores = {}

    for item in candidates:
        final_scores[item] = (
            weights["user_knn"]
            * normalized["user_knn"].get(item, 0.0)
            +
            weights["item_knn"]
            * normalized["item_knn"].get(item, 0.0)
            +
            weights["content_based"]
            * normalized["content_based"].get(item, 0.0)
        )

    ranked = sorted(
        final_scores.items(),
        key=lambda x: (-x[1], x[0])
    )

    return [item for item, score in ranked[:k]]


def build_recommendation_cache(
    models,
    exclude_by_user,
    weight_configs
):
    """Build recommendation lists for every user and weight config."""

    caches = {
        config_name: {}
        for config_name in weight_configs
    }

    users = list(exclude_by_user.keys())
    total = len(users)

    print(f"Generating recommendations for {total:,} users...")

    for start in range(0, total, BATCH_SIZE):
        batch_users = users[start:start + BATCH_SIZE]

        for user in batch_users:
            exclude = exclude_by_user[user]

            for config_name, weights in weight_configs.items():
                caches[config_name][user] = recommend_for_user(
                    models,
                    user,
                    exclude,
                    weights,
                    k=TOP_K
                )

        done = min(start + len(batch_users), total)
        print(f"  Processed {done:,}/{total:,} users")

    return caches


def evaluate_cache(cache, eval_data):
    """Evaluate a precomputed recommendation cache."""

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

    # Fit all three models using train only.
    print("\nFitting User-KNN...")
    user_model = UserKNN(n_neighbors=N_NEIGHBORS)
    user_model.fit(train)

    print("\nFitting Item-KNN...")
    item_model = ItemKNN(n_neighbors=N_NEIGHBORS)
    item_model.fit(train)

    print("\nFitting Content-Based...")
    content_model = ContentBased(batch_size=BATCH_SIZE)
    content_model.fit(train)

    models = {
        "user_knn": user_model,
        "item_knn": item_model,
        "content_based": content_model
    }

    # Tune weights on validation only.
    print("\nPreparing validation data...")

    val_data = make_eval_data(
        train,
        val,
        test,
        which="val",
        only_played=False
    )

    val_caches = build_recommendation_cache(
        models,
        val_data["exclude"],
        WEIGHT_CONFIGS
    )

    validation_rows = []

    print("\nEvaluating weight configurations on validation...")

    for config_name, weights in WEIGHT_CONFIGS.items():
        result = evaluate_cache(
            val_caches[config_name],
            val_data
        )

        row = {
            "config": config_name,
            "weights": str(weights),
            **result
        }

        validation_rows.append(row)

        print(
            f"\n{config_name}: "
            + " | ".join(
                f"{metric}: {result[metric]:.4f}"
                for metric in (
                    "precision",
                    "recall",
                    "ndcg",
                    "hit_rate",
                    "coverage"
                )
            )
        )

    validation_df = pd.DataFrame(validation_rows)
    validation_df = validation_df.sort_values(
        "ndcg",
        ascending=False
    )

    REPORTS.mkdir(parents=True, exist_ok=True)
    validation_df.to_csv(VALIDATION_RESULTS, index=False)

    best_config = validation_df.iloc[0]["config"]
    best_weights = WEIGHT_CONFIGS[best_config]
    
    # Refit all models using train + validation
    # after selecting the best weights on validation.
    print("\nRefitting models on train + validation...")

    train_val = pd.concat(
        [train, val],
        ignore_index=True
    )

    user_model = UserKNN(n_neighbors=N_NEIGHBORS)
    user_model.fit(train_val)

    item_model = ItemKNN(n_neighbors=N_NEIGHBORS)
    item_model.fit(train_val)

    content_model = ContentBased(batch_size=BATCH_SIZE)
    content_model.fit(train_val)

    models = {
        "user_knn": user_model,
        "item_knn": item_model,
        "content_based": content_model
    }

    print("\nBest validation configuration:")
    print(f"  Config: {best_config}")
    print(f"  Weights: {best_weights}")
    print(f"  Validation NDCG@10: {validation_df.iloc[0]['ndcg']:.6f}")
    
    # Evaluate the selected weights on test only once.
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

    print("\nGenerating test recommendations...")

    test_cache = build_recommendation_cache(
        models,
        test_data_all["exclude"],
        {best_config: best_weights}
    )[best_config]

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
            "config": best_config,
            "weights": str(best_weights),
            "answer": answer,
            **result
        })

        print(
            "  "
            + " | ".join(
                f"{metric}: {result[metric]:.4f}"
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

    pd.DataFrame(test_rows).to_csv(
        TEST_RESULTS,
        index=False
    )

    print("\nSaved results:")
    print(f"  {VALIDATION_RESULTS.relative_to(ROOT)}")
    print(f"  {TEST_RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
