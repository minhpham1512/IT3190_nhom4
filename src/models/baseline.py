"""s26–s27: ba baseline Random, Most Popular, Most Played.

Mọi thứ "học" (độ phổ biến, giờ chơi, danh mục game của Random) chỉ tính trên dữ liệu fit,
luôn chấm trên test.
Chạy (từ thư mục gốc repo):
    python -m src.models.baseline                     # GĐ4: fit trên train → reports/baseline_results.csv
    python -m src.models.baseline --fit-on train_val  # bảng cuối: fit trên train + val như các mô hình GĐ5
                                                      #   → reports/baseline_results_final.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluate import evaluate, make_eval_data
from src.tuning import save_recs

ROOT = Path(__file__).resolve().parents[2]   # src/models/baseline.py → lên 2 cấp là gốc repo
PROCESSED = ROOT / "data" / "processed"
RESULTS = {   # dữ liệu fit → file kết quả
    "train": ROOT / "reports" / "baseline_results.csv",
    "train_val": ROOT / "reports" / "baseline_results_final.csv",
}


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


def main(fit_on: str = "train"):
    """fit_on="train" (GĐ4) hoặc "train_val" (so với các mô hình GĐ5, vốn fit lại trên train + val)."""
    train, val, test = (pd.read_parquet(PROCESSED / f"{name}.parquet")
                        for name in ("train", "val", "test"))
    fit_data = train if fit_on == "train" else pd.concat([train, val], ignore_index=True)
    print(f"Fit trên {fit_on}: {len(fit_data):,} tương tác")
    catalog = sorted(fit_data["item_id"].unique())

    models = {
        "Random": lambda: make_random_recommender(catalog, seed=42),
        "Most Popular": lambda: make_ranking_recommender(popularity_ranking(fit_data)),
        "Most Played": lambda: make_ranking_recommender(playtime_ranking(fit_data)),
    }

    rows = []
    for answer, only_played in [("tất cả game", False), ("chỉ game đã mở", True)]:
        eval_data = make_eval_data(train, val, test, which="test", only_played=only_played)
        for name, build in models.items():
            # build() tạo lại mô hình mỗi lần → Random dùng lại seed 42 cho mỗi cách chấm
            result = evaluate(build(), eval_data, k=10)
            rows.append({"model": name, "answer": answer, **result})
            print(f"{name:13s} | {answer:15s} | "
                  + "  ".join(f"{m} {result[m]:.4f}" for m in
                              ("precision", "recall", "ndcg", "hit_rate", "coverage")))

    if fit_on == "train_val":
        # Lưu top-10 test cho GĐ7 (cùng tập loại trừ ở hai cách chấm → sinh một lần).
        exclude = make_eval_data(train, val, test, which="test")["exclude"]
        for name, build in models.items():
            recommend = build()
            save_recs(name.lower().replace(" ", "_"),
                      {user: recommend(user, known, 10) for user, known in exclude.items()})

    out = RESULTS[fit_on]
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Đã lưu {out.relative_to(ROOT)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Chấm 3 baseline trên test")
    parser.add_argument("--fit-on", choices=list(RESULTS), default="train",
                        help="dữ liệu để tính độ phổ biến / giờ chơi (mặc định: train)")
    main(parser.parse_args().fit_on)
