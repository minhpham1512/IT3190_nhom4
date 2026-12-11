"""Item-KNN recommender for Steam games.

Run from project root:
    python -m src.models.item_knn
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.evaluate import make_eval_data
from src.models.user_knn import find_neighbors, knn_similarity
from src.tuning import evaluate_test, load_splits, run_grid


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "item_knn_results.csv"

# Lưới số láng giềng K chấm trên val (L7 – KNN).
K_GRID = [10, 25, 50, 100, 200, 400]


class ItemKNN:
    """Item-based collaborative filtering using cosine similarity."""

    def __init__(self, n_neighbors=100):
        self.n_neighbors = n_neighbors

        self.user_ids = None
        self.item_ids = None
        self.user_to_idx = None
        self.item_to_idx = None

        self.user_item = None
        self.item_similarity = None

    def fit(self, train):
        """Build user-item matrix and find similar games."""

        required = {"user_id", "item_id", "score"}
        missing = required - set(train.columns)

        if missing:
            raise ValueError(f"Missing columns: {missing}")

        print("Building User-Item matrix...")

        user_codes, self.user_ids = pd.factorize(
            train["user_id"], sort=True
        )
        item_codes, self.item_ids = pd.factorize(
            train["item_id"], sort=True
        )

        self.user_ids = np.asarray(self.user_ids)
        self.item_ids = np.asarray(self.item_ids)

        self.user_to_idx = {
            user: idx for idx, user in enumerate(self.user_ids)
        }
        self.item_to_idx = {
            item: idx for idx, item in enumerate(self.item_ids)
        }

        scores = train["score"].to_numpy(dtype=np.float32)

        self.user_item = csr_matrix(
            (scores, (user_codes, item_codes)),
            shape=(len(self.user_ids), len(self.item_ids)),
            dtype=np.float32
        )

        self.user_item.sum_duplicates()
        self.user_item.eliminate_zeros()

        print(
            f"User-Item matrix: {self.user_item.shape}, "
            f"{self.user_item.nnz:,} interactions"
        )

        # Mỗi hàng là một game với vector người sở hữu của nó.
        item_user = self.user_item.T.tocsr()

        # Tìm láng giềng MỘT lần với K lớn nhất, K nhỏ hơn chỉ cần cắt bớt.
        self.nn_indices, self.nn_sims = find_neighbors(
            item_user, self.n_neighbors
        )
        self.set_n_neighbors(self.n_neighbors)

        return self

    def set_n_neighbors(self, k):
        """Đổi số láng giềng mà không tìm lại (k <= số láng giềng đã tìm lúc fit)."""

        self.n_neighbors = k
        self.item_similarity = knn_similarity(self.nn_indices, self.nn_sims, k)

        print(
            f"Item similarity matrix (K={k}): {self.item_similarity.shape}, "
            f"{self.item_similarity.nnz:,} similarities"
        )

        return self

    def score_batch(self, user_indices):
        """Điểm mọi game cho một lô user: tổng (điểm game đã có × độ giống game)."""

        scores = self.user_item[user_indices] @ self.item_similarity
        return scores.toarray()

    def recommend(self, user, exclude, k=10):
        """Recommend top-k unseen games for one user."""

        user_idx = self.user_to_idx.get(user)

        if user_idx is None:
            return []

        history = self.user_item.getrow(user_idx)

        if history.nnz == 0:
            return []

        # Accumulate similarity scores from games in user's history.
        candidate_indices = []
        candidate_scores = []

        for item_idx, weight in zip(history.indices, history.data):
            similar_games = self.item_similarity.getrow(item_idx)

            if similar_games.nnz == 0:
                continue

            candidate_indices.append(similar_games.indices)
            candidate_scores.append(
                similar_games.data * weight
            )

        if not candidate_indices:
            return []

        candidate_indices = np.concatenate(candidate_indices)
        candidate_scores = np.concatenate(candidate_scores)

        scores = np.zeros(
            len(self.item_ids), dtype=np.float32
        )

        # np.add.at correctly accumulates repeated candidate indices.
        np.add.at(scores, candidate_indices, candidate_scores)

        # Remove games already known by this user.
        excluded_indices = [
            self.item_to_idx[item]
            for item in exclude
            if item in self.item_to_idx
        ]

        if excluded_indices:
            scores[excluded_indices] = 0.0

        candidates = np.flatnonzero(scores > 0)

        if len(candidates) == 0:
            return []

        # Highest score first; item_id ascending breaks ties.
        order = np.lexsort(
            (self.item_ids[candidates], -scores[candidates])
        )

        top_indices = candidates[order[:k]]

        return self.item_ids[top_indices].tolist()



def main():
    train, val, test, train_val = load_splits()

    # 1. Fit trên train một lần với K lớn nhất, cắt dần cho từng K, chấm val.
    val_data = make_eval_data(train, val, test, which="val", only_played=False)
    base = ItemKNN(n_neighbors=max(K_GRID)).fit(train)

    def get_model(n_neighbors):
        return base.set_n_neighbors(n_neighbors)

    best, _ = run_grid(
        "item_knn",
        [{"n_neighbors": k} for k in K_GRID],
        get_model,
        val_data
    )
    del base

    # 2. Fit lại trên train + val với K đã chọn, chấm test một lần.
    model = ItemKNN(**best).fit(train_val)
    rows = evaluate_test(model, train, val, test, {"model": "Item-KNN", **best},
                          save_as="item_knn")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS, index=False)
    print(f"Results saved to: {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
