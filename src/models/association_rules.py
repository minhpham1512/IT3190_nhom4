
"""Association Rules recommender using FP-Growth (L12).

Run from project root:
    python -m src.models.association_rules
"""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from mlxtend.frequent_patterns import fpgrowth, association_rules

from src.evaluate import make_eval_data
from src.tuning import evaluate_test, load_splits, run_grid


# Lưới ngưỡng chấm trên val. FP-Growth chỉ chạy MỘT lần ở ngưỡng thấp nhất;
# ngưỡng cao hơn = lọc bớt luật (luật có support/confidence >= ngưỡng không đổi).
SUPPORT_GRID = [0.005, 0.01, 0.02, 0.05, 0.1]
CONFIDENCE_GRID = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
# Support < 0,5% không thử: FP-Growth ở 0,5% đã mất ~1 giờ trên CPU và NDCG gần bão hòa
# (0,01 → 0,005 chỉ tăng ~1%), ghi vào phần hạn chế của báo cáo.


class AssociationRules:
    def __init__(
        self,
        min_support=0.01,
        min_confidence=0.1,
        max_len=2,
    ):
        self.min_support = min_support
        self.min_confidence = min_confidence
        self.max_len = max_len

        self.user_items = {}
        self.rules = pd.DataFrame()
        self.rules_by_antecedent = {}

    def fit(self, train, cache_path=None):
        """Learn frequent itemsets and association rules from train.

        cache_path - (tùy chọn) file Parquet lưu luật đã khai thác. FP-Growth ở support thấp
                     mất gần 1 giờ; có cache thì mở rộng lưới ngưỡng chỉ cần lọc lại luật.
                     Cache gắn với đúng dữ liệu và ngưỡng: đổi dữ liệu/ngưỡng phải xóa file.
        """

        # Mỗi user là một transaction.
        data = train[["user_id", "item_id"]].drop_duplicates()

        if data.empty:
            raise ValueError("Training data is empty.")

        # Factorize user_id và item_id.
        user_codes, user_ids = pd.factorize(
            data["user_id"], sort=True
        )
        item_codes, item_ids = pd.factorize(
            data["item_id"], sort=True
        )

        # Xây dựng ma trận user-item dạng sparse.
        matrix = csr_matrix(
            (
                np.ones(len(data), dtype=np.bool_),
                (user_codes, item_codes),
            ),
            shape=(len(user_ids), len(item_ids)),
            dtype=np.bool_,
        )

        self.user_ids = np.asarray(user_ids)
        self.item_ids = np.asarray(item_ids)
        self.user_to_idx = {u: i for i, u in enumerate(self.user_ids)}
        self.item_to_idx = {g: i for i, g in enumerate(self.item_ids)}
        self.user_matrix = matrix.astype(np.float64).tocsr()

        if cache_path is not None and Path(cache_path).exists():
            print("Loading cached rules:", cache_path)
            rules = pd.read_parquet(cache_path)
        else:
            rules = self._mine_rules(matrix, user_ids, item_ids)
            if cache_path is not None:
                Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
                rules[RULE_COLUMNS].to_parquet(cache_path, index=False)
                print("Saved rules cache:", cache_path)

        if rules.empty:
            raise ValueError(
                "No association rules found. "
                "Try reducing min_confidence."
            )

        self.rules = rules
        self._index_rules()

        # Lưu lịch sử game của từng user trong train.
        self.user_items = (
            data.groupby("user_id")["item_id"]
            .agg(set)
            .to_dict()
        )

        print("Association rules:", len(self.rules))
        print("Users with history:", len(self.user_items))

        return self

    def _mine_rules(self, matrix, user_ids, item_ids):
        """FP-Growth + sinh luật A -> B (một game -> một game)."""

        # Chuyển sang sparse DataFrame để sử dụng mlxtend.
        transactions = pd.DataFrame.sparse.from_spmatrix(
            matrix,
            index=user_ids,
            columns=item_ids,
        )

        transactions = transactions.astype(
            pd.SparseDtype("bool", False)
        )

        print("Number of transactions:", len(transactions))
        print("Number of games:", len(item_ids))
        print("Mining frequent itemsets...")

        # Khai thác tập phổ biến bằng FP-Growth.
        frequent_itemsets = fpgrowth(
            transactions,
            min_support=self.min_support,
            use_colnames=True,
            max_len=self.max_len,
            verbose=0,
        )

        print("Frequent itemsets:", len(frequent_itemsets))

        # Chỉ giữ các tập có ít nhất 2 game.
        pairs = frequent_itemsets[
            frequent_itemsets["itemsets"].map(len) >= 2
        ]

        if pairs.empty:
            raise ValueError(
                "No frequent pairs found. "
                "Try reducing min_support."
            )

        # Sinh các luật kết hợp.
        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=self.min_confidence,
        )

        # Chỉ sử dụng luật A -> B.
        rules = rules[
            (rules["antecedents"].map(len) == 1)
            & (rules["consequents"].map(len) == 1)
        ].copy()

        rules["antecedent_item"] = rules["antecedents"].map(
            lambda x: next(iter(x))
        )

        rules["consequent_item"] = rules["consequents"].map(
            lambda x: next(iter(x))
        )

        rules = rules.sort_values(
            ["confidence", "lift", "support"],
            ascending=False,
        ).reset_index(drop=True)

        return rules[RULE_COLUMNS]

    def _index_rules(self):
        """Lập chỉ mục luật: game A -> [(game B, confidence)] và ma trận luật A × B."""

        self.rules_by_antecedent = {}

        for row in self.rules.itertuples(index=False):
            self.rules_by_antecedent.setdefault(
                row.antecedent_item, []
            ).append((row.consequent_item, float(row.confidence)))

        n_items = len(self.item_ids)
        rows = self.rules["antecedent_item"].map(self.item_to_idx).to_numpy()
        cols = self.rules["consequent_item"].map(self.item_to_idx).to_numpy()

        self.rule_matrix = csr_matrix(
            (self.rules["confidence"].to_numpy(dtype=np.float64), (rows, cols)),
            shape=(n_items, n_items),
            dtype=np.float64,
        )

    def subset(self, min_support, min_confidence):
        """Mô hình mới chỉ giữ luật đạt ngưỡng cao hơn, không cần khai thác lại."""

        if min_support < self.min_support or min_confidence < self.min_confidence:
            raise ValueError("Ngưỡng mới phải >= ngưỡng đã dùng lúc fit.")

        model = copy.copy(self)
        model.min_support = min_support
        model.min_confidence = min_confidence
        model.rules = self.rules[
            (self.rules["support"] >= min_support)
            & (self.rules["confidence"] >= min_confidence)
        ].reset_index(drop=True)
        model._index_rules()
        model.tuning_info = {"n_rules": len(model.rules)}

        return model

    def score_batch(self, user_indices):
        """Điểm mọi game cho một lô user = tổng confidence các luật A -> B được kích hoạt."""

        scores = self.user_matrix[user_indices] @ self.rule_matrix
        return scores.toarray()

    def recommend(self, user, exclude, k=10):
        """Recommend games based on the user's existing games."""

        history = self.user_items.get(user, set())
        excluded = set(exclude)

        scores = {}

        # Mỗi game đã có có thể kích hoạt nhiều luật A -> B.
        for source_item in history:
            related_rules = self.rules_by_antecedent.get(
                source_item, []
            )

            for candidate, confidence in related_rules:
                if candidate in excluded:
                    continue

                # Cộng confidence từ các luật được kích hoạt.
                scores[candidate] = (
                    scores.get(candidate, 0.0) + confidence
                )

        # Xếp hạng theo tổng confidence giảm dần.
        ranked_items = sorted(
            scores,
            key=lambda item: (-scores[item], item),
        )

        return ranked_items[:k]



RULE_COLUMNS = [
    "antecedent_item",
    "consequent_item",
    "support",
    "confidence",
    "lift",
]


def save_rules(rules, root, top_n=50):
    """Lưu luật kết hợp.

    - Toàn bộ luật (hàng chục nghìn dòng) → data/processed/association_rules.parquet (không lên git).
    - top_n luật lift cao nhất kèm tên game → reports/association_rules_top50.csv,
      làm ví dụ "người có A thường có B" cho báo cáo và demo.
    """
    rules = rules[RULE_COLUMNS].copy()
    for column in ("antecedent_item", "consequent_item"):
        rules[column] = rules[column].astype(str)

    full_path = root / "data" / "processed" / "association_rules.parquet"
    full_path.parent.mkdir(parents=True, exist_ok=True)
    rules.to_parquet(full_path, index=False)

    # Tên game lấy từ file thư viện (đủ cho mọi game user sở hữu; steam_games thiếu một số id).
    items = pd.read_parquet(root / "data" / "interim" / "items.parquet")
    name_of = dict(zip(items["item_id"].astype(str), items["item_name"]))

    top = rules.sort_values(
        ["lift", "confidence", "support"],
        ascending=False,
    ).head(top_n)
    top.insert(1, "antecedent_name", top["antecedent_item"].map(name_of))
    top.insert(3, "consequent_name", top["consequent_item"].map(name_of))

    top_path = root / "reports" / f"association_rules_top{top_n}.csv"
    top_path.parent.mkdir(parents=True, exist_ok=True)
    top.to_csv(top_path, index=False)

    print("\nSaved rules to:", full_path)
    print("Saved top rules to:", top_path)


def main():
    root = Path(__file__).resolve().parents[2]
    train, val, test, train_val = load_splits()

    # 1. Khai thác một lần trên train ở ngưỡng thấp nhất, lọc cho từng cặp ngưỡng, chấm val.
    val_data = make_eval_data(train, val, test, which="val", only_played=False)
    min_s, min_c = min(SUPPORT_GRID), min(CONFIDENCE_GRID)
    cache = root / "data" / "processed" / "cache" / f"ar_rules_train_s{min_s}_c{min_c}.parquet"
    base = AssociationRules(
        min_support=min_s,
        min_confidence=min_c,
        max_len=2,
    ).fit(train, cache_path=cache)

    configs = [
        {"min_support": s, "min_confidence": c}
        for s in SUPPORT_GRID
        for c in CONFIDENCE_GRID
    ]
    best, _ = run_grid(
        "association_rules",
        configs,
        lambda min_support, min_confidence: base.subset(min_support, min_confidence),
        val_data,
    )
    del base

    # 2. Khai thác lại trên train + val với ngưỡng đã chọn, chấm test một lần.
    model = AssociationRules(max_len=2, **best).fit(train_val)
    save_rules(model.rules, root)
    print("Number of rules:", len(model.rules))

    rows = evaluate_test(
        model, train, val, test,
        {"model": "Association Rules", "variant": "AR-owned", **best},
        save_as="association_rules",
    )

    output_path = root / "reports" / "association_rules_results.csv"
    pd.DataFrame(rows).to_csv(output_path, index=False)
    print("Saved results to:", output_path)


if __name__ == "__main__":
    main()
