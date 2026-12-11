"""User-KNN recommender for Steam games.

Run from project root:
    python -m src.models.user_knn
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

from src.evaluate import make_eval_data
from src.tuning import evaluate_test, load_splits, run_grid


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "user_knn_results.csv"

# Lưới số láng giềng K chấm trên val (L7 – KNN).
K_GRID = [10, 25, 50, 100, 200, 400]


def find_neighbors(rows, n_neighbors):
    """Tìm n_neighbors hàng giống nhất (cosine) cho mọi hàng của ma trận thưa.

    Input:  rows        - CSR, mỗi hàng là một user (User-KNN) hoặc một game (Item-KNN)
            n_neighbors - số láng giềng tối đa cần giữ
    Output: (indices, sims) - mảng (số hàng × n_neighbors+1), đã xếp theo độ giống giảm dần;
            có thể chứa chính hàng đó, sẽ bỏ ở knn_similarity
    """
    n_rows = rows.shape[0]

    if n_rows <= 1:
        raise ValueError("Need at least two rows to build a KNN model.")

    # +1 vì kết quả thường chứa chính hàng đang hỏi.
    n_query = min(n_neighbors + 1, n_rows)

    print(
        f"Finding nearest neighbours (cosine): {n_rows:,} rows, "
        f"keeping at most {n_query - 1} per row..."
    )

    model = NearestNeighbors(
        n_neighbors=n_query,
        metric="cosine",
        algorithm="brute",
        n_jobs=-1
    )
    model.fit(rows)
    distances, indices = model.kneighbors(rows)

    return indices, 1.0 - distances


def knn_similarity(nn_indices, nn_sims, k):
    """Ma trận độ giống thưa chỉ giữ k láng giềng đầu của mỗi hàng.

    Bỏ chính hàng đó và láng giềng có độ giống <= 0, giữ tối đa k láng giềng còn lại
    theo đúng thứ tự độ giống giảm dần (giống vòng lặp của bản cũ).
    """
    n_rows, width = nn_indices.shape

    if k > width - 1 and width < n_rows:
        raise ValueError(f"k={k} lớn hơn số láng giềng đã tìm ({width - 1}).")

    keep = (nn_indices != np.arange(n_rows)[:, None]) & (nn_sims > 0)
    keep &= np.cumsum(keep, axis=1) <= k

    rows, cols = np.nonzero(keep)

    return csr_matrix(
        (
            nn_sims[rows, cols].astype(np.float32),
            (rows.astype(np.int32), nn_indices[rows, cols].astype(np.int32))
        ),
        shape=(n_rows, n_rows),
        dtype=np.float32
    )


class UserKNN:
    """User-based collaborative filtering using cosine similarity."""

    def __init__(self, n_neighbors=100):
        self.n_neighbors = n_neighbors

        self.user_ids = None
        self.item_ids = None
        self.user_to_idx = None
        self.item_to_idx = None

        self.user_item = None
        self.user_similarity = None

    def fit(self, train):
        """Build User-Item matrix and find similar users."""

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

        # Tìm láng giềng MỘT lần với K lớn nhất cần dùng; K nhỏ hơn chỉ cần cắt bớt
        # (set_n_neighbors), không phải tìm lại → quét lưới K rẻ.
        self.nn_indices, self.nn_sims = find_neighbors(
            self.user_item, self.n_neighbors
        )
        self.set_n_neighbors(self.n_neighbors)

        return self

    def set_n_neighbors(self, k):
        """Đổi số láng giềng mà không tìm lại (k <= số láng giềng đã tìm lúc fit)."""

        self.n_neighbors = k
        self.user_similarity = knn_similarity(self.nn_indices, self.nn_sims, k)

        print(
            f"User similarity matrix (K={k}): {self.user_similarity.shape}, "
            f"{self.user_similarity.nnz:,} similarities"
        )

        return self

    def score_batch(self, user_indices):
        """Điểm mọi game cho một lô user: tổng có trọng số độ giống của láng giềng."""

        scores = self.user_similarity[user_indices] @ self.user_item
        return scores.toarray()

    def recommend(self, user, exclude, k=10):
        """Recommend top-k unseen games for one user."""

        user_idx = self.user_to_idx.get(user)

        if user_idx is None:
            return []

        # Similar users and their similarity weights.
        neighbors = self.user_similarity.getrow(user_idx)

        if neighbors.nnz == 0:
            return []

        # Weighted sum of games owned by similar users.
        scores = neighbors.dot(self.user_item)
        scores = np.asarray(scores.toarray()).ravel()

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
    base = UserKNN(n_neighbors=max(K_GRID)).fit(train)

    def get_model(n_neighbors):
        return base.set_n_neighbors(n_neighbors)

    best, _ = run_grid(
        "user_knn",
        [{"n_neighbors": k} for k in K_GRID],
        get_model,
        val_data
    )
    del base

    # 2. Fit lại trên train + val với K đã chọn, chấm test một lần.
    model = UserKNN(**best).fit(train_val)
    rows = evaluate_test(model, train, val, test, {"model": "User-KNN", **best},
                          save_as="user_knn")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(RESULTS, index=False)
    print(f"Results saved to: {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
