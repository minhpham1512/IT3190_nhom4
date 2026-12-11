
"""K-means recommender for Steam games.

Run from project root:
    python -m src.models.kmeans
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from src.evaluate import make_eval_data
from src.tuning import evaluate_test, load_splits, run_grid


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

# Lưới số cụm chấm trên val (L4–5). K=1 = một cụm duy nhất ≈ Most Popular (kiểm tra code).
K_GRID = [1, 5, 10, 20, 50, 100, 200]
SILHOUETTE_SAMPLE = 10_000
RANDOM_STATE = 42


class KMeansRecommender:
    """User clustering recommender using MiniBatchKMeans."""

    def __init__(
        self,
        n_clusters=50,
        random_state=RANDOM_STATE,
    ):
        self.n_clusters = n_clusters
        self.random_state = random_state

        self.user_ids = None
        self.item_ids = None

        self.user_to_idx = {}
        self.item_to_idx = {}

        self.user_item = None
        self.labels = None

        self.cluster_item_scores = None
        self.global_item_scores = None

        # Số đo chất lượng phân cụm, ghi vào bảng tinh chỉnh.
        self.tuning_info = {}

    def fit(self, train):
        """Build user-item matrix and cluster users."""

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
            dtype=np.float32,
        )

        self.user_item.sum_duplicates()
        self.user_item.eliminate_zeros()

        n_users, n_items = self.user_item.shape

        if n_users < 2:
            raise ValueError("Need at least two users for K-means.")

        if self.n_clusters > n_users:
            raise ValueError(
                f"n_clusters={self.n_clusters} exceeds "
                f"number of users={n_users}."
            )

        print(
            f"User-Item matrix: {self.user_item.shape}, "
            f"{self.user_item.nnz:,} interactions"
        )

        # Normalize each user's vector to reduce library-size effects.
        print("Normalizing user vectors...")

        user_features = normalize(
            self.user_item,
            norm="l2",
            axis=1,
            copy=True,
        ).tocsr()

        # Cluster users.
        print(f"Training MiniBatchKMeans with K={self.n_clusters}...")

        model = MiniBatchKMeans(
            n_clusters=self.n_clusters,
            random_state=self.random_state,
            batch_size=4096,
            max_iter=100,
            n_init=3,
        )

        self.labels = model.fit_predict(user_features)

        # Inertia (tổng bình phương khoảng cách tới tâm cụm) cho hình elbow;
        # silhouette trên mẫu 10.000 user vì tính đủ 62.000 user tốn O(n^2).
        silhouette = np.nan
        if self.n_clusters > 1:
            silhouette = silhouette_score(
                user_features,
                self.labels,
                sample_size=min(SILHOUETTE_SAMPLE, n_users),
                random_state=self.random_state,
            )
        self.tuning_info = {
            "inertia": float(model.inertia_),
            "silhouette": float(silhouette),
        }

        cluster_sizes = np.bincount(
            self.labels,
            minlength=self.n_clusters,
        )

        print("Clustering completed.")
        print("Number of clusters:", self.n_clusters)
        print("Smallest cluster:", cluster_sizes.min())
        print("Largest cluster:", cluster_sizes.max())
        print("Inertia:", model.inertia_)
        print("Silhouette (sample):", silhouette)

        # Build cluster-user membership matrix.
        cluster_user = csr_matrix(
            (
                np.ones(n_users, dtype=np.float32),
                (
                    self.labels,
                    np.arange(n_users),
                ),
            ),
            shape=(self.n_clusters, n_users),
            dtype=np.float32,
        )

        # Aggregate game scores inside each cluster.
        print("Building cluster game profiles...")

        cluster_item_scores = cluster_user @ self.user_item

        self.cluster_item_scores = cluster_item_scores.toarray()

        # Global popularity for users absent from training.
        self.global_item_scores = np.asarray(
            self.user_item.sum(axis=0)
        ).ravel()

        print("Cluster game profiles:", self.cluster_item_scores.shape)

        return self

    def score_batch(self, user_indices):
        """Điểm mọi game cho một lô user = hồ sơ game của cụm chứa user đó."""

        return self.cluster_item_scores[self.labels[user_indices]]

    def recommend(self, user, exclude, k=10):
        """Recommend top-k unseen games from the user's cluster."""

        user_idx = self.user_to_idx.get(user)

        if user_idx is None:
            scores = self.global_item_scores.copy()
        else:
            cluster_id = self.labels[user_idx]
            scores = self.cluster_item_scores[cluster_id].copy()

        # Exclude games already owned by the user.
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

        # Sort by score descending, item_id ascending.
        order = np.lexsort(
            (self.item_ids[candidates], -scores[candidates])
        )

        top_indices = candidates[order[:k]]

        return self.item_ids[top_indices].tolist()


def main():
    train, val, test, train_val = load_splits()

    # 1. Fit trên train với từng K, chấm val (kèm inertia và silhouette).
    val_data = make_eval_data(train, val, test, which="val", only_played=False)

    def get_model(n_clusters):
        return KMeansRecommender(
            n_clusters=n_clusters,
            random_state=RANDOM_STATE,
        ).fit(train)

    best, _ = run_grid(
        "kmeans",
        [{"n_clusters": k} for k in K_GRID],
        get_model,
        val_data,
    )

    # 2. Fit lại trên train + val với K đã chọn, chấm test một lần.
    final_model = KMeansRecommender(
        random_state=RANDOM_STATE,
        **best,
    ).fit(train_val)

    rows = evaluate_test(final_model, train, val, test, {"model": "K-means", **best},
                          save_as="kmeans")

    REPORTS.mkdir(parents=True, exist_ok=True)
    results_path = REPORTS / "kmeans_results.csv"
    pd.DataFrame(rows).to_csv(results_path, index=False)

    # Cụm của từng user (62k dòng → data/, không lên git), dùng cho demo và hình PCA.
    clusters_path = PROCESSED / "kmeans_user_clusters.parquet"
    pd.DataFrame({
        "user_id": final_model.user_ids.astype(str),
        "cluster_id": final_model.labels,
    }).to_parquet(clusters_path, index=False)

    print("Saved results to:", results_path)
    print("Saved user clusters to:", clusters_path)


if __name__ == "__main__":
    main()
