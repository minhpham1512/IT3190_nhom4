"""s26: vòng chấm điểm dùng chung cho MỌI mô hình gợi ý (cùng tập test, cùng thước đo)."""
import pandas as pd

from src.metrics import (catalog_coverage, hit_rate_at_k, ndcg_at_k,
                         precision_at_k, recall_at_k)


def user_sets(df: pd.DataFrame, only_played: bool = False) -> dict:
    """{user_id: set id game của user trong bảng df}; only_played=True chỉ lấy game đã mở."""
    if only_played:
        df = df[df["played"]]
    return df.groupby("user_id", observed=True)["item_id"].agg(set).to_dict()


def make_eval_data(train, val, test, which="test", only_played=False) -> dict:
    """Chuẩn bị đáp án và tập game cần loại cho từng user (tính một lần, dùng cho mọi mô hình).

    Input:  train, val, test - bảng có cột user_id, item_id, played
            which            - "val" (tinh chỉnh) hoặc "test" (báo cáo kết quả cuối)
            only_played      - True: đáp án chỉ gồm game user đã mở (played = True)
    Output: dict gồm
            relevant - {user: set game đáp án}
            exclude  - {user: set game user đã biết, không được gợi ý}
                       chấm val  → game train
                       chấm test → game train + val (game test là đáp án, KHÔNG loại)
            n_items  - số game trong train (mẫu số của coverage)
    """
    if which not in ("val", "test"):
        raise ValueError(f"which phải là 'val' hoặc 'test', nhận {which!r}")
    seen_train = user_sets(train)
    seen_val = user_sets(val)
    relevant = user_sets(val if which == "val" else test, only_played)

    exclude = {}
    for user in relevant:
        known = seen_train.get(user, set())
        if which == "test":
            known = known | seen_val.get(user, set())
        exclude[user] = known
    return {"relevant": relevant, "exclude": exclude,
            "n_items": train["item_id"].nunique()}


def evaluate(recommend_fn, eval_data: dict, k: int = 10) -> dict:
    """Chấm một mô hình bất kỳ.

    Input:  recommend_fn - hàm (user, exclude, k) -> list id game đã xếp hạng, không chứa game trong exclude
            eval_data    - kết quả make_eval_data
            k            - độ dài danh sách gợi ý
    Output: dict precision, recall, ndcg, hit_rate (trung bình trên user), coverage, n_users
    """
    relevant_of, exclude_of = eval_data["relevant"], eval_data["exclude"]
    if not relevant_of:
        raise ValueError("không có user nào có đáp án")

    sums = {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "hit_rate": 0.0}
    all_recs = []
    for user, relevant in relevant_of.items():
        recs = recommend_fn(user, exclude_of[user], k)
        all_recs.append(recs)
        sums["precision"] += precision_at_k(recs, relevant, k)
        sums["recall"] += recall_at_k(recs, relevant, k)
        sums["ndcg"] += ndcg_at_k(recs, relevant, k)
        sums["hit_rate"] += hit_rate_at_k(recs, relevant, k)

    n_users = len(relevant_of)
    result = {name: total / n_users for name, total in sums.items()}
    result["coverage"] = catalog_coverage(all_recs, eval_data["n_items"], k)
    result["n_users"] = n_users
    return result
