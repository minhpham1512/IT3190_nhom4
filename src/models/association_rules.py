
"""Association Rules recommender using FP-Growth."""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from mlxtend.frequent_patterns import fpgrowth, association_rules

from src.evaluate import make_eval_data, evaluate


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

    def fit(self, train):
        """Learn frequent itemsets and association rules from train."""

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

        if rules.empty:
            raise ValueError(
                "No association rules found. "
                "Try reducing min_confidence."
            )

        self.rules = rules

        # Lập chỉ mục: game A -> danh sách game B được gợi ý.
        self.rules_by_antecedent = {}

        for row in rules.itertuples(index=False):
            antecedent = row.antecedent_item
            consequent = row.consequent_item
            confidence = float(row.confidence)

            self.rules_by_antecedent.setdefault(
                antecedent, []
            ).append((consequent, confidence))

        # Lưu lịch sử game của từng user trong train.
        self.user_items = (
            data.groupby("user_id")["item_id"]
            .agg(set)
            .to_dict()
        )

        print("Association rules:", len(self.rules))
        print("Users with history:", len(self.user_items))

        return self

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

    # Load train, validation and test data.
    train = pd.read_parquet(
        root / "data" / "processed" / "train.parquet"
    )
    val = pd.read_parquet(
        root / "data" / "processed" / "val.parquet"
    )
    test = pd.read_parquet(
        root / "data" / "processed" / "test.parquet"
    )

    train_val = pd.concat(
        [train, val],
        ignore_index=True
    )

    print("=" * 60)
    print("FINAL TRAINING: Association Rules AR-0")
    print("=" * 60)

    print(f"Train interactions: {len(train):,}")
    print(f"Validation interactions: {len(val):,}")
    print(f"Train + Validation: {len(train_val):,}")
    print(f"Test interactions: {len(test):,}")

    # AR-0: Each user is a transaction containing owned games.
    # Hyperparameters were selected using validation data.
    model = AssociationRules(
        min_support=0.01,
        min_confidence=0.1,
        max_len=2,
    )

    model.fit(train_val)

    # Save final association rules.
    save_rules(model.rules, root)
    print("Number of rules:", len(model.rules))

    # Evaluate on test data.
    results = []

    for only_played, answer in [
        (False, "all games"),
        (True, "played games only"),
    ]:
        eval_data = make_eval_data(
            train,
            val,
            test,
            which="test",
            only_played=only_played,
        )

        metrics = evaluate(
            model.recommend,
            eval_data,
            k=10,
        )

        results.append({
            "model": "Association Rules",
            "variant": "AR-0-owned",
            "answer": answer,
            **metrics,
        })

        print("\nAnswer:", answer)
        print(metrics)

    # Save final evaluation results.
    results_df = pd.DataFrame(results)

    output_path = (
        root / "reports" / "association_rules_results.csv"
    )

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)
    print(results_df.to_string(index=False))

    print("\nSaved results to:", output_path)


if __name__ == "__main__":
    main()
