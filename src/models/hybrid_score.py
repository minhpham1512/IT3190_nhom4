"""s33: Hybrid Weighted Score Fusion = User-KNN + Item-KNN + Content-Based.

Quy trình (chống rò rỉ test):
    1. Fit 3 mô hình trên train, chấm mọi cấu hình trọng số trên val.
    2. Chọn cấu hình có NDCG@10 trên val cao nhất.
    3. Fit lại 3 mô hình trên train + val, chấm test ĐÚNG MỘT LẦN với cấu hình đã chọn.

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
N_CANDIDATES = 100   # số ứng viên lấy từ mỗi mô hình trước khi trộn
TOP_K = 10

# RAM khoảng 8 GB: batch nhỏ để hạn chế bộ nhớ.
BATCH_SIZE = 32

MODEL_NAMES = ("user_knn", "item_knn", "content_based")

# Lưới trọng số chấm trên val. Mọi bộ trọng số cộng lại bằng 1.
WEIGHT_CONFIGS = {
    "user_060_item_030_cb_010": {
        "user_knn": 0.6,
        "item_knn": 0.3,
        "content_based": 0.1
    }
}

# Cấu hình tốt nhất trên val, dùng cho đặc trưng hybrid ở GĐ6 (src/models/reranking).
# Phải khớp dòng đầu của hybrid_score_validation_results.csv; main() cảnh báo nếu lệch.
BEST_CONFIG = "user_060_item_030_cb_010"
BEST_WEIGHTS = WEIGHT_CONFIGS[BEST_CONFIG]


def top_sparse_score_map(score_row, item_ids, exclude, k):
    """Get top-k unseen positive scores directly from a sparse row."""

    candidates = score_row.indices
    scores = score_row.data

    # Only keep positive scores.
    valid = scores > 0
    candidates = candidates[valid]
    scores = scores[valid]

    # Remove already-owned items.
    if exclude and len(candidates):
        valid = ~np.isin(item_ids[candidates], list(exclude))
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
    order = np.lexsort((item_ids[candidates], -scores))

    return {
        item_ids[idx]: float(score)
        for idx, score in zip(candidates[order], scores[order])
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


def get_batch_scores(model, model_name, users):
    """Calculate sparse prediction scores for a batch of users.

    Output: (ma trận điểm CSR, vị trí trong `users` của các user mô hình biết)
    """

    indices = [model.user_to_idx.get(user) for user in users]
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
        scores = model.user_similarity[model_indices] @ model.user_item
    elif model_name == "item_knn":
        # User-item matrix x item similarity.
        scores = model.user_item[model_indices] @ model.item_similarity
    elif model_name == "content_based":
        # User profiles x item TF-IDF transpose.
        scores = model.user_profiles[model_indices] @ model.item_tfidf.T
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

    final_scores = {
        item: sum(
            weight * score_maps[model_name].get(item, 0.0)
            for model_name, weight in weights.items()
        )
        for item in candidates
    }

    ranked = sorted(final_scores.items(), key=lambda x: (-x[1], x[0]))

    return [item for item, score in ranked[:k]]


def build_recommendation_cache(models, exclude_by_user, weight_configs):
    """Sinh top-k cho mọi user và mọi cấu hình trọng số.

    Điểm của 3 mô hình chỉ tính một lần cho mỗi batch user, rồi trộn theo từng cấu hình.
    Output: {config_name: {user: list item_id}}
    """

    users = list(exclude_by_user.keys())
    total = len(users)
    caches = {config_name: {} for config_name in weight_configs}

    print(f"Generating recommendations for {total:,} users...")
    print(f"Batch size: {BATCH_SIZE}")

    for start in range(0, total, BATCH_SIZE):
        batch_users = users[start:start + BATCH_SIZE]

        # Each user has one score map per model.
        batch_score_maps = {
            user: {name: {} for name in MODEL_NAMES}
            for user in batch_users
        }

        # Process one model at a time to reduce peak memory.
        for model_name in MODEL_NAMES:
            model = models[model_name]

            score_matrix, valid_positions = get_batch_scores(
                model, model_name, batch_users
            )

            if score_matrix is None:
                continue

            for row_idx, batch_pos in enumerate(valid_positions):
                user = batch_users[batch_pos]

                score_map = top_sparse_score_map(
                    score_matrix.getrow(row_idx),
                    model.item_ids,
                    exclude_by_user[user],
                    N_CANDIDATES
                )

                batch_score_maps[user][model_name] = normalize_score_map(score_map)

            del score_matrix

        for config_name, weights in weight_configs.items():
            for user in batch_users:
                caches[config_name][user] = combine_score_maps(
                    batch_score_maps[user], weights, TOP_K
                )

        done = min(start + len(batch_users), total)

        if done % (BATCH_SIZE * 200) < BATCH_SIZE or done == total:
            print(f"  Processed {done:,}/{total:,} users ({done / total:.1%})")

    return caches


def evaluate_cache(cache, eval_data):
    """Evaluate precomputed recommendations."""

    def recommend_fn(user, exclude, k):
        return cache.get(user, [])[:k]

    return evaluate(recommend_fn, eval_data, k=TOP_K)


def fit_models(data):
    """Fit User-KNN, Item-KNN và Content-Based trên cùng một bảng tương tác."""

    print("\nFitting User-KNN...")
    user_model = UserKNN(n_neighbors=N_NEIGHBORS).fit(data)

    print("\nFitting Item-KNN...")
    item_model = ItemKNN(n_neighbors=N_NEIGHBORS).fit(data)

    print("\nFitting Content-Based...")
    content_model = ContentBased(batch_size=BATCH_SIZE).fit(data)

    return {
        "user_knn": user_model,
        "item_knn": item_model,
        "content_based": content_model
    }


def format_metrics(result):
    return " | ".join(
        f"{metric}: {result[metric]:.4f}"
        for metric in ("precision", "recall", "ndcg", "hit_rate", "coverage")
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
    # 1. Fit trên train, chấm mọi cấu hình trên val
    # --------------------------------------------------
    models = fit_models(train)

    val_data = make_eval_data(train, val, test, which="val", only_played=False)

    print("\nEvaluating weight configurations on validation...")
    val_caches = build_recommendation_cache(models, val_data["exclude"], WEIGHT_CONFIGS)

    validation_rows = []

    for config_name, weights in WEIGHT_CONFIGS.items():
        result = evaluate_cache(val_caches[config_name], val_data)
        validation_rows.append({"config": config_name, "weights": str(weights), **result})
        print(f"  {config_name}: {format_metrics(result)}")

    validation_df = pd.DataFrame(validation_rows).sort_values("ndcg", ascending=False)

    REPORTS.mkdir(parents=True, exist_ok=True)
    validation_df.to_csv(VALIDATION_RESULTS, index=False)

    # --------------------------------------------------
    # 2. Chọn cấu hình tốt nhất trên val
    # --------------------------------------------------
    best_config = validation_df.iloc[0]["config"]
    best_weights = WEIGHT_CONFIGS[best_config]

    print("\nBest validation configuration:")
    print(f"  Config: {best_config}")
    print(f"  Weights: {best_weights}")
    print(f"  Validation NDCG@10: {validation_df.iloc[0]['ndcg']:.6f}")

    if best_config != BEST_CONFIG:
        print(
            f"\nCẢNH BÁO: val chọn {best_config} nhưng BEST_CONFIG = {BEST_CONFIG}. "
            "Cập nhật BEST_CONFIG rồi chạy lại GĐ6 (reranking dùng BEST_WEIGHTS)."
        )

    # Giải phóng mô hình fit trên train trước khi fit lại.
    del models, val_caches

    # --------------------------------------------------
    # 3. Fit lại trên train + val, chấm test một lần
    # --------------------------------------------------
    print("\nRefitting models on train + validation...")
    train_val = pd.concat([train, val], ignore_index=True)
    models = fit_models(train_val)

    test_data_all = make_eval_data(train, val, test, which="test", only_played=False)
    test_data_played = make_eval_data(train, val, test, which="test", only_played=True)

    print("\nGenerating test recommendations...")
    test_cache = build_recommendation_cache(
        models, test_data_all["exclude"], {best_config: best_weights}
    )[best_config]

    test_rows = []

    for answer, eval_data in [
        ("all games", test_data_all),
        ("played games only", test_data_played)
    ]:
        result = evaluate_cache(test_cache, eval_data)
        test_rows.append({
            "model": "Hybrid Weighted Score Fusion",
            "config": best_config,
            "weights": str(best_weights),
            "answer": answer,
            **result
        })
        print(f"\nTest ({answer}): {format_metrics(result)}")
        print(f"  Users: {result['n_users']:,}")

    pd.DataFrame(test_rows).to_csv(TEST_RESULTS, index=False)

    print("\nSaved results:")
    print(f"  {VALIDATION_RESULTS.relative_to(ROOT)}")
    print(f"  {TEST_RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
