"""s27: baseline Most Popular (xếp game theo số user sở hữu trong train)."""
import pandas as pd

from src.metrics import (catalog_coverage, hit_rate_at_k, ndcg_at_k,
                         precision_at_k, recall_at_k)


def popularity_ranking(train: pd.DataFrame) -> list:
    """Xếp game theo số user sở hữu trong train, giảm dần.

    Input:  train - bảng có cột user_id, item_id
    Output: list id game, game phổ biến nhất đứng đầu; hòa thì item_id nhỏ đứng trước
    """
    counts = train.groupby("item_id", observed=True)["user_id"].size().rename("n").reset_index()
    counts = counts.sort_values(["n", "item_id"], ascending=[False, True])
    return counts["item_id"].tolist()


def recommend_popular(ranking: list, exclude: set, k: int) -> list:
    """Lấy k game phổ biến nhất mà user chưa có trong `exclude`."""
    recs = []
    for item in ranking:
        if item not in exclude:
            recs.append(item)
            if len(recs) == k:
                break
    return recs


def user_sets(df: pd.DataFrame, only_played: bool = False) -> dict:
    """{user_id: set id game của user trong bảng df}; only_played=True chỉ lấy game đã mở."""
    if only_played:
        df = df[df["played"]]
    return df.groupby("user_id", observed=True)["item_id"].agg(set).to_dict()


def evaluate_popular(
    train, val, test, which="test", k=10, only_played=False,
    *, split=None, played_only_answers=None,
) -> dict:
    """Chấm Most Popular trên val hoặc test.

    Ứng viên = game có trong train, trừ game user đã biết:
      chấm val  → loại game train của user
      chấm test → loại game train + val của user (test là đáp án, KHÔNG được loại)
    only_played=True: đáp án chỉ gồm game user đã mở (played = True)
    Output: dict điểm trung bình trên các user có đáp án
    """
    # Accept the older notebook argument names for compatibility.
    if split is not None:
        which = split
    if played_only_answers is not None:
        only_played = played_only_answers

    if which not in ("val", "test"):
        raise ValueError("which must be 'val' or 'test'")

    ranking = popularity_ranking(train)
    seen_train = user_sets(train)
    seen_val = user_sets(val)
    relevant_of = user_sets(val if which == "val" else test, only_played)

    sums = {"precision": 0.0, "recall": 0.0, "ndcg": 0.0, "hit_rate": 0.0}
    all_recs = []
    for user, relevant in relevant_of.items():
        exclude = seen_train.get(user, set())
        if which == "test":
            exclude = exclude | seen_val.get(user, set())
        recs = recommend_popular(ranking, exclude, k)
        all_recs.append(recs)
        sums["precision"] += precision_at_k(recs, relevant, k)
        sums["recall"] += recall_at_k(recs, relevant, k)
        sums["ndcg"] += ndcg_at_k(recs, relevant, k)
        sums["hit_rate"] += hit_rate_at_k(recs, relevant, k)

    n_users = len(relevant_of)
    result = {name: total / n_users for name, total in sums.items()}
    result["coverage"] = catalog_coverage(all_recs, len(ranking), k)
    result["n_users"] = n_users
    return result
