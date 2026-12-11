
"""K-means recommender for Steam games.

Run from project root:
    python -m src.models.kmeans
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize

from src.evaluate import evaluate, make_eval_data


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

K_CANDIDATES = [20, 50, 100]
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

        cluster_sizes = np.bincount(
            self.labels,
            minlength=self.n_clusters,
        )

        print("Clustering completed.")
        print("Number of clusters:", self.n_clusters)
        print("Smallest cluster:", cluster_sizes.min())
        print("Largest cluster:", cluster_sizes.max())
        print("Inertia:", model.inertia_)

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


def evaluate_validation(model, train, val, test):
    """Evaluate one K value on validation data using all games."""

    eval_data = make_eval_data(
        train,
        val,
        test,
        which="val",
        only_played=False,
    )

    result = evaluate(
        model.recommend,
        eval_data,
        k=10,
    )

    return result



def main():
    print("Loading processed data...")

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

    # K=20 was selected previously using validation data.
    best_k = 20

    print("\n" + "=" * 60)
    print("FINAL MODEL: K-means")
    print("Selected K:", best_k)
    print("=" * 60)

    # Refit the final model using Train + Validation.
    final_model = KMeansRecommender(
        n_clusters=best_k,
        random_state=RANDOM_STATE,
    )

    final_model.fit(train_val)

    # Cache recommendations for both evaluation settings.
    cache = {}

    def recommend_fn(user, exclude, k):
        if user not in cache:
            cache[user] = final_model.recommend(
                user,
                exclude,
                k,
            )
        return cache[user]

    rows = []

    for answer, only_played in [
        ("all games", False),
        ("played games only", True),
    ]:
        print(f"\nEvaluating test: {answer}")

        eval_data = make_eval_data(
            train,
            val,
            test,
            which="test",
            only_played=only_played,
        )

        result = evaluate(
            recommend_fn,
            eval_data,
            k=10,
        )

        rows.append({
            "model": "K-means",
            "n_clusters": best_k,
            "answer": answer,
            **result,
        })

        print(
            "  "
            + " | ".join(
                f"{metric}: {result[metric]:.4f}"
                for metric in (
                    "precision",
                    "recall",
                    "ndcg",
                    "hit_rate",
                    "coverage",
                )
            )
        )

        print(f"  Users: {result['n_users']:,}")

    REPORTS.mkdir(parents=True, exist_ok=True)

    # Save official test results.
    results_path = REPORTS / "kmeans_results.csv"

    pd.DataFrame(rows).to_csv(
        results_path,
        index=False,
    )

    # Save final user-to-cluster assignments (62k dòng → data/, không lên git).
    clusters_path = PROCESSED / "kmeans_user_clusters.parquet"

    pd.DataFrame({
        "user_id": final_model.user_ids.astype(str),
        "cluster_id": final_model.labels,
    }).to_parquet(
        clusters_path,
        index=False,
    )

    print("\n" + "=" * 60)
    print("FINAL TEST RESULTS")
    print("=" * 60)

    print(pd.DataFrame(rows).to_string(index=False))

    print("\nSaved results to:", results_path)
    print("Saved user clusters to:", clusters_path)


if __name__ == "__main__":
    main()
