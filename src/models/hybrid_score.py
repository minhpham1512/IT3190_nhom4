"""s33: Hybrid Weighted Score Fusion = User-KNN + Item-KNN + Content-Based.

Quy trình (chống rò rỉ test):
    1. Fit 3 mô hình trên train (số láng giềng K của mỗi KNN lấy từ bảng tinh chỉnh
       reports/tuning/<mô hình>_val.csv), chấm MỌI bộ trọng số trên val.
    2. Chọn bộ trọng số có NDCG@10 trên val cao nhất.
    3. Fit lại 3 mô hình trên train + val, chấm test ĐÚNG MỘT LẦN với bộ đã chọn.

Lưới trọng số: mọi bộ (w_user, w_item, w_cb) bước 0,1, cộng lại bằng 1 (66 bộ), GỒM CẢ
3 điểm góc (1,0,0), (0,1,0), (0,0,1) = từng mô hình đứng riêng. Nhờ có điểm góc, trên val
hybrid không thể thua mô hình đơn tốt nhất; nếu điểm góc thắng thì kết luận trung thực là
"kết hợp không giúp".

Run from project root:
    python -m src.models.hybrid_score
"""

from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import evaluate, make_eval_data
from src.models.user_knn import UserKNN
from src.models.item_knn import ItemKNN
from src.models.content_based import ContentBased
from src.tuning import TUNING_DIR, format_metrics, load_best, load_splits, save_recs


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

VALIDATION_RESULTS = TUNING_DIR / "hybrid_score_val.csv"
TEST_RESULTS = REPORTS / "hybrid_score_results.csv"

TOP_K = 10
N_CANDIDATES = 100   # số ứng viên lấy từ mỗi mô hình trước khi trộn
BATCH_SIZE = 128

MODEL_NAMES = ("user_knn", "item_knn", "content_based")
WEIGHT_STEP = 0.1


def config_name(weights):
    """(0.6, 0.3, 0.1) -> 'user_060_item_030_cb_010'."""
    w_user, w_item, w_cb = (round(100 * w) for w in weights)
    return f"user_{w_user:03d}_item_{w_item:03d}_cb_{w_cb:03d}"


def make_weight_configs(step=WEIGHT_STEP):
    """Mọi bộ trọng số không âm, bước `step`, tổng bằng 1 (tính cả điểm góc)."""
    n = round(1 / step)
    configs = {}
    for a, b in product(range(n + 1), repeat=2):
        if a + b <= n:
            weights = (a / n, b / n, (n - a - b) / n)
            configs[config_name(weights)] = dict(zip(MODEL_NAMES, weights))
    return configs


WEIGHT_CONFIGS = make_weight_configs()


def load_neighbors():
    """Số láng giềng đã chọn trên val cho User-KNN và Item-KNN."""
    return {
        "user_knn": load_best("user_knn", ["n_neighbors"])["n_neighbors"],
        "item_knn": load_best("item_knn", ["n_neighbors"])["n_neighbors"],
    }


def load_best_weights():
    """Bộ trọng số tốt nhất trên val (dùng cho đặc trưng hybrid ở GĐ6, src/models/reranking)."""
    if not VALIDATION_RESULTS.exists():
        raise FileNotFoundError(
            f"Chưa có {VALIDATION_RESULTS.relative_to(ROOT)}: chạy python -m src.models.hybrid_score trước."
        )
    df = pd.read_csv(VALIDATION_RESULTS)
    best = df.loc[df["ndcg"].idxmax(), "config"]
    return WEIGHT_CONFIGS[best]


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
    """Combine normalized scores using Weighted Score Fusion (một bộ trọng số)."""
    return combine_many(score_maps, np.array([[weights[m]] for m in MODEL_NAMES]), k)[0]


def combine_many(score_maps, weight_matrix, k=TOP_K):
    """Trộn điểm của 3 mô hình theo NHIỀU bộ trọng số cùng lúc.

    Input:  score_maps    - {tên mô hình: {item: điểm đã chuẩn hóa về [0, 1]}}
            weight_matrix - mảng (3 × số bộ trọng số), hàng theo thứ tự MODEL_NAMES
    Output: list (mỗi bộ trọng số một list top-k item); hòa điểm thì item_id nhỏ trước
    """
    candidates = sorted(set().union(*(m.keys() for m in score_maps.values())))
    n_configs = weight_matrix.shape[1]

    if not candidates:
        return [[] for _ in range(n_configs)]

    # Ma trận điểm (số ứng viên × 3), game mô hình không gợi ý được 0 điểm.
    scores = np.array([
        [score_maps[name].get(item, 0.0) for name in MODEL_NAMES]
        for item in candidates
    ])
    # Làm tròn để hai tổng bằng nhau về toán (khác nhau ~1e-17 do thứ tự cộng số thực)
    # được coi là hòa và xếp theo item_id, kết quả không phụ thuộc cách nhân ma trận.
    final = np.round(scores @ weight_matrix, 12)

    # Ứng viên đã xếp theo item_id tăng dần, sort ổn định (stable) giữ thứ tự đó khi hòa.
    return [
        [candidates[i] for i in np.argsort(-final[:, c], kind="stable")[:k]]
        for c in range(n_configs)
    ]


def build_recommendation_cache(models, exclude_by_user, weight_configs):
    """Sinh top-k cho mọi user và mọi bộ trọng số.

    Điểm của 3 mô hình chỉ tính một lần cho mỗi lô user, rồi trộn theo mọi bộ trọng số
    bằng một phép nhân ma trận.
    Output: {config_name: {user: list item_id}}
    """

    users = list(exclude_by_user.keys())
    total = len(users)
    names = list(weight_configs)
    weight_matrix = np.array([
        [weight_configs[name][model] for name in names]
        for model in MODEL_NAMES
    ])
    caches = {name: {} for name in names}

    print(f"Generating recommendations for {total:,} users, {len(names)} weight configs...")

    for start in range(0, total, BATCH_SIZE):
        batch_users = users[start:start + BATCH_SIZE]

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

        for user in batch_users:
            for name, recs in zip(names, combine_many(batch_score_maps[user], weight_matrix)):
                caches[name][user] = recs

        done = min(start + len(batch_users), total)

        if done % (BATCH_SIZE * 100) < BATCH_SIZE or done == total:
            print(f"  Processed {done:,}/{total:,} users ({done / total:.1%})")

    return caches


def evaluate_cache(cache, eval_data):
    """Evaluate precomputed recommendations."""

    def recommend_fn(user, exclude, k):
        return cache.get(user, [])[:k]

    return evaluate(recommend_fn, eval_data, k=TOP_K)


def fit_models(data, neighbors):
    """Fit User-KNN, Item-KNN và Content-Based trên cùng một bảng tương tác."""

    print(f"\nFitting User-KNN (K={neighbors['user_knn']})...")
    user_model = UserKNN(n_neighbors=neighbors["user_knn"]).fit(data)

    print(f"\nFitting Item-KNN (K={neighbors['item_knn']})...")
    item_model = ItemKNN(n_neighbors=neighbors["item_knn"]).fit(data)

    print("\nFitting Content-Based...")
    content_model = ContentBased(batch_size=BATCH_SIZE).fit(data)

    return {
        "user_knn": user_model,
        "item_knn": item_model,
        "content_based": content_model
    }


def main():
    train, val, test, train_val = load_splits()
    neighbors = load_neighbors()

    # --------------------------------------------------
    # 1. Fit trên train, chấm mọi bộ trọng số trên val
    # --------------------------------------------------
    models = fit_models(train, neighbors)

    val_data = make_eval_data(train, val, test, which="val", only_played=False)

    print("\nEvaluating weight configurations on validation...")
    val_caches = build_recommendation_cache(models, val_data["exclude"], WEIGHT_CONFIGS)

    validation_rows = []

    for name, weights in WEIGHT_CONFIGS.items():
        result = evaluate_cache(val_caches[name], val_data)
        validation_rows.append({
            "config": name,
            **{f"w_{m}": w for m, w in weights.items()},
            **result,
        })

    # Giữ thứ tự lưới (không sắp xếp) để idxmax chọn bộ đứng trước khi hòa.
    validation_df = pd.DataFrame(validation_rows)
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    validation_df.to_csv(VALIDATION_RESULTS, index=False)

    print(validation_df.sort_values("ndcg", ascending=False).head(10).to_string(index=False))

    # --------------------------------------------------
    # 2. Chọn bộ trọng số tốt nhất trên val
    # --------------------------------------------------
    best_row = validation_df.loc[validation_df["ndcg"].idxmax()]
    best_config = best_row["config"]
    best_weights = WEIGHT_CONFIGS[best_config]

    print(f"\nBest validation configuration: {best_config} {best_weights}")
    print(f"  Validation NDCG@10: {best_row['ndcg']:.6f}")
    for corner in ("user_100_item_000_cb_000", "user_000_item_100_cb_000", "user_000_item_000_cb_100"):
        print(f"  Góc {corner}: NDCG {validation_df.set_index('config').loc[corner, 'ndcg']:.6f}")

    # Giải phóng mô hình fit trên train trước khi fit lại.
    del models, val_caches

    # --------------------------------------------------
    # 3. Fit lại trên train + val, chấm test một lần
    # --------------------------------------------------
    print("\nRefitting models on train + validation...")
    models = fit_models(train_val, neighbors)

    test_data_all = make_eval_data(train, val, test, which="test", only_played=False)
    test_data_played = make_eval_data(train, val, test, which="test", only_played=True)

    print("\nGenerating test recommendations...")
    test_cache = build_recommendation_cache(
        models, test_data_all["exclude"], {best_config: best_weights}
    )[best_config]
    save_recs("hybrid", test_cache)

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
        print(f"Test ({answer}): {format_metrics(result)} | users {result['n_users']:,}")

    pd.DataFrame(test_rows).to_csv(TEST_RESULTS, index=False)

    print("\nSaved results:")
    print(f"  {VALIDATION_RESULTS.relative_to(ROOT)}")
    print(f"  {TEST_RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
