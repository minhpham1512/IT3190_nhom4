"""Tinh chỉnh tham số trên val và chấm test, dùng chung cho mọi mô hình GĐ5.

Quy trình chống rò rỉ test (giống hybrid_score.py):
    1. Fit trên train, chấm MỌI cấu hình trên val, lưu hết vào reports/tuning/<tên>_val.csv
       (kể cả cấu hình thua: đây là bằng chứng "vì sao chọn tham số này").
    2. Chọn cấu hình có NDCG@10 trên val cao nhất (hòa thì lấy cấu hình đứng trước trong lưới).
    3. Fit lại trên train + val với cấu hình đã chọn, chấm test ĐÚNG MỘT LẦN.

Mô hình dùng được với `recommend_all` cần có:
    user_to_idx, item_to_idx, item_ids  - ánh xạ id <-> chỉ số dòng/cột
    score_batch(user_indices)            - ma trận điểm đặc (số user × số game)
    recommend(user, exclude, k)          - dùng cho user mô hình chưa từng thấy
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd

from src.evaluate import evaluate, make_eval_data


ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
TUNING_DIR = ROOT / "reports" / "tuning"

TOP_K = 10
METRICS = ("precision", "recall", "ndcg", "hit_rate", "coverage")


def load_splits():
    """Đọc train, val, test và ghép train + val (dữ liệu fit của mô hình cuối)."""
    train, val, test = (
        pd.read_parquet(PROCESSED / f"{name}.parquet")
        for name in ("train", "val", "test")
    )
    train_val = pd.concat([train, val], ignore_index=True)
    print(f"Train {len(train):,} | Val {len(val):,} | Test {len(test):,} tương tác")
    return train, val, test, train_val


def top_k_from_row(scores, item_ids, k=TOP_K):
    """Lấy k game điểm dương cao nhất; hòa điểm thì item_id nhỏ đứng trước.

    Cho cùng kết quả với cách `recommend` của từng mô hình (lexsort trên toàn bộ ứng viên),
    nhưng chỉ sắp xếp nhóm nhỏ có điểm >= điểm thứ k nên nhanh hơn nhiều.
    """
    candidates = np.flatnonzero(scores > 0)
    if len(candidates) > k:
        kth_score = np.partition(scores[candidates], -k)[-k]
        candidates = candidates[scores[candidates] >= kth_score]
    order = np.lexsort((item_ids[candidates], -scores[candidates]))
    return item_ids[candidates[order[:k]]].tolist()


def recommend_all(model, exclude_by_user, k=TOP_K, batch_size=512):
    """Sinh top-k cho mọi user trong `exclude_by_user` theo từng lô (batch).

    Input:  model           - mô hình đã fit (xem docstring đầu file)
            exclude_by_user - {user: set game không được gợi ý}
    Output: {user: list id game}
    """
    users = list(exclude_by_user)
    known = [u for u in users if u in model.user_to_idx]
    recs = {}

    for start in range(0, len(known), batch_size):
        batch = known[start:start + batch_size]
        indices = np.fromiter(
            (model.user_to_idx[u] for u in batch), dtype=np.int64, count=len(batch)
        )
        scores = model.score_batch(indices)

        for row, user in zip(scores, batch):
            excluded = [
                model.item_to_idx[item]
                for item in exclude_by_user[user]
                if item in model.item_to_idx
            ]
            if excluded:
                row[excluded] = 0.0
            recs[user] = top_k_from_row(row, model.item_ids, k)

    # User mô hình chưa từng thấy (hiếm): để mô hình tự xử lý.
    for user in users:
        if user not in recs:
            recs[user] = model.recommend(user, exclude_by_user[user], k)

    return recs


RECS_DIR = PROCESSED / "test_recs"


def save_recs(name, recs):
    """Lưu top-k trên test của một mô hình → data/processed/test_recs/<name>.parquet.

    GĐ7 (src/analysis.py) và demo đọc lại file này để phân tích theo nhóm user,
    thiên lệch phổ biến, ví dụ định tính mà không phải fit lại mô hình.
    Output: bảng dài user_id, rank (1..k), item_id (đều dạng chuỗi trừ rank)
    """
    rows = [
        (str(user), rank, str(item))
        for user, items in recs.items()
        for rank, item in enumerate(items, start=1)
    ]
    df = pd.DataFrame(rows, columns=["user_id", "rank", "item_id"])
    df["rank"] = df["rank"].astype("int16")
    RECS_DIR.mkdir(parents=True, exist_ok=True)
    path = RECS_DIR / f"{name}.parquet"
    df.to_parquet(path, index=False)
    print(f"Saved test recommendations: {path.relative_to(ROOT)}")


def load_recs(name):
    """Đọc lại kết quả save_recs → {user_id: list item_id theo thứ tự hạng}."""
    path = RECS_DIR / f"{name}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"Chưa có {path.relative_to(ROOT)}: chạy lại mô hình tương ứng.")
    df = pd.read_parquet(path).sort_values(["user_id", "rank"])
    return df.groupby("user_id", sort=False)["item_id"].agg(list).to_dict()


def evaluate_recs(recs, eval_data, k=TOP_K):
    """Chấm một bộ gợi ý đã sinh sẵn bằng bộ chấm chung."""
    return evaluate(lambda user, exclude, kk: recs.get(user, [])[:kk], eval_data, k=k)


def format_metrics(result):
    return " | ".join(f"{m}: {result[m]:.4f}" for m in METRICS)


def run_grid(name, configs, get_model, val_data, k=TOP_K):
    """Chấm mọi cấu hình trên val, lưu CSV, trả về cấu hình tốt nhất.

    Input:  name      - tên file kết quả: reports/tuning/<name>_val.csv
            configs   - list dict tham số, ví dụ [{"n_neighbors": 10}, ...]
            get_model - hàm(**config) -> mô hình đã fit trên TRAIN với cấu hình đó
            val_data  - make_eval_data(..., which="val")
    Output: (dict cấu hình tốt nhất, DataFrame kết quả mọi cấu hình)
    """
    rows = []
    print(f"\nTinh chỉnh {name} trên val: {len(configs)} cấu hình")

    for config in configs:
        start = time.perf_counter()
        model = get_model(**config)
        recs = recommend_all(model, val_data["exclude"], k)
        result = evaluate_recs(recs, val_data, k)
        seconds = time.perf_counter() - start

        # Thông tin phụ của mô hình (ví dụ inertia, silhouette của K-means).
        extra = getattr(model, "tuning_info", {})
        rows.append({**config, **result, **extra, "seconds": round(seconds, 1)})
        print(f"  {config}: {format_metrics(result)} ({seconds:.0f}s)")

    df = pd.DataFrame(rows)
    TUNING_DIR.mkdir(parents=True, exist_ok=True)
    path = TUNING_DIR / f"{name}_val.csv"
    df.to_csv(path, index=False)

    best = best_config(df, list(configs[0]))
    print(f"Tốt nhất trên val: {best} (NDCG {df['ndcg'].max():.4f}) → {path.relative_to(ROOT)}")
    return best, df


def best_config(df, params):
    """Dòng NDCG cao nhất; idxmax lấy dòng đầu tiên nếu hòa."""
    # Đọc từng ô theo kiểu của cột (lấy cả dòng sẽ ép int thành float, ví dụ K = 200.0).
    idx = df["ndcg"].idxmax()
    values = {p: df.at[idx, p] for p in params}
    return {p: (v.item() if hasattr(v, "item") else v) for p, v in values.items()}


def load_best(name, params):
    """Đọc cấu hình đã chọn trên val từ reports/tuning/<name>_val.csv.

    Dùng khi mô hình khác cần tham số này (hybrid, reranker) để chỉ có MỘT nguồn sự thật.
    """
    path = TUNING_DIR / f"{name}_val.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Chưa có {path.relative_to(ROOT)}: chạy python -m src.models.{name} trước."
        )
    return best_config(pd.read_csv(path), params)


def evaluate_test(model, train, val, test, info, save_as=None):
    """Chấm mô hình cuối (fit trên train + val) trên test với hai cách chấm đáp án.

    Input:  info    - các cột mô tả thêm vào mỗi dòng, ví dụ {"model": "User-KNN", "n_neighbors": 50}
            save_as - (tùy chọn) tên file lưu top-k test cho GĐ7, xem save_recs
    Output: list 2 dòng kết quả ("all games", "played games only")
    """
    data_all = make_eval_data(train, val, test, which="test", only_played=False)
    data_played = make_eval_data(train, val, test, which="test", only_played=True)

    # Tập loại trừ giống nhau ở hai cách chấm → sinh gợi ý một lần.
    recs = recommend_all(model, data_all["exclude"])
    if save_as is not None:
        save_recs(save_as, recs)

    rows = []
    for answer, eval_data in [("all games", data_all), ("played games only", data_played)]:
        result = evaluate_recs(recs, eval_data)
        rows.append({**info, "answer": answer, **result})
        print(f"Test ({answer}): {format_metrics(result)} | users {result['n_users']:,}")
    return rows
