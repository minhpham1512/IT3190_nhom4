"""s26–s27: ba baseline Random, Most Popular, Most Played.

Mọi thứ "học" (độ phổ biến, giờ chơi) chỉ tính trên train.
Chạy: python -m src.models.baseline   (từ thư mục gốc repo)
"""
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import evaluate, make_eval_data

ROOT = Path(__file__).resolve().parents[2]   # src/models/baseline.py → lên 2 cấp là gốc repo
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "baseline_results_final.csv"


def popularity_ranking(train: pd.DataFrame) -> list:
    """Xếp game theo số user sở hữu trong train, giảm dần.

    Input:  train - bảng có cột user_id, item_id
    Output: list id game, game phổ biến nhất đứng đầu; hòa thì item_id nhỏ đứng trước
    """
    counts = train.groupby("item_id", observed=True)["user_id"].size().rename("n").reset_index()
    counts = counts.sort_values(["n", "item_id"], ascending=[False, True])
    return counts["item_id"].tolist()


def playtime_ranking(train: pd.DataFrame, min_owners: int = 50) -> list:
    """Xếp game theo TRUNG VỊ giờ chơi của người sở hữu trong train, giảm dần.

    Vì sao trung vị mà không tổng (phát hiện s15): tổng giờ bị vài tài khoản treo máy kéo lên
    và vẫn chủ yếu đo độ phổ biến; trung vị đo "người chơi điển hình chơi bao lâu".
    Vì sao cần min_owners: game 2 người sở hữu, 1 người chơi 3.000 giờ thì trung vị ảo.

    Input:  train      - bảng có cột item_id, playtime_forever
            min_owners - chỉ xếp hạng game có >= min_owners người sở hữu
    Output: list id game; game không đủ người sở hữu xếp cuối theo độ phổ biến
    """
    stats = (train.groupby("item_id", observed=True)["playtime_forever"]
             .agg(n="size", median="median").reset_index())
    enough = stats[stats["n"] >= min_owners].sort_values(
        ["median", "n", "item_id"], ascending=[False, False, True])
    rest = stats[stats["n"] < min_owners].sort_values(["n", "item_id"], ascending=[False, True])
    return enough["item_id"].tolist() + rest["item_id"].tolist()


def top_k_from_ranking(ranking: list, exclude: set, k: int) -> list:
    """Lấy k game đầu bảng xếp hạng mà user chưa có trong `exclude`."""
    recs = []
    for item in ranking:
        if item not in exclude:
            recs.append(item)
            if len(recs) == k:
                break
    return recs


def make_ranking_recommender(ranking: list):
    """Biến một bảng xếp hạng chung thành hàm (user, exclude, k) -> list cho evaluate()."""
    def recommend(user, exclude, k):
        return top_k_from_ranking(ranking, exclude, k)
    return recommend


def make_random_recommender(items: list, seed: int = 42):
    """Hàm gợi ý k game ngẫu nhiên (không lặp, không thuộc exclude) cho evaluate().

    Dùng một rng chung tạo một lần → kết quả lặp lại được vì evaluate duyệt user theo thứ tự cố định.
    Lấy mẫu kiểu "rút rồi bỏ nếu trùng": user chỉ có vài trăm / 9.000+ game nên hầu như không phải rút lại.
    """
    rng = np.random.default_rng(seed)
    items = np.asarray(items)

    def recommend(user, exclude, k):
        k = min(k, len(items) - len(exclude))
        recs, chosen = [], set()
        while len(recs) < k:
            item = items[rng.integers(len(items))]
            if item not in exclude and item not in chosen:
                chosen.add(item)
                recs.append(item)
        return recs
    return recommend



def main():
    train, val, test = (
        pd.read_parquet(PROCESSED / f"{name}.parquet")
        for name in ("train", "val", "test")
    )

    train_val = pd.concat(
        [train, val],
        ignore_index=True
    )

    print(f"Train interactions: {len(train):,}")
    print(f"Validation interactions: {len(val):,}")
    print(f"Train + Validation: {len(train_val):,}")
    print(f"Test interactions: {len(test):,}")

    catalog = sorted(train_val["item_id"].unique())

    models = {
        "Random": lambda: make_random_recommender(
            catalog,
            seed=42
        ),
        "Most Popular": lambda: make_ranking_recommender(
            popularity_ranking(train_val)
        ),
        "Most Played": lambda: make_ranking_recommender(
            playtime_ranking(train_val)
        ),
    }

    rows = []

    for answer, only_played in [
        ("all games", False),
        ("played games only", True)
    ]:
        eval_data = make_eval_data(
            train,
            val,
            test,
            which="test",
            only_played=only_played
        )

        for name, build in models.items():
            result = evaluate(
                build(),
                eval_data,
                k=10
            )

            rows.append({
                "model": name,
                "answer": answer,
                **result
            })

            print(
                f"{name:13s} | {answer:20s} | "
                + "  ".join(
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

    RESULTS.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(
        RESULTS,
        index=False
    )

    print(f"\nResults saved to {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()