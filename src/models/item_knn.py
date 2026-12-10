"""Item-KNN recommender for Steam games.

Run from project root:
    python -m src.models.item_knn
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

from src.evaluate import evaluate, make_eval_data


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "item_knn_results.csv"

N_NEIGHBORS = 100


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

        # Each row now represents one game and its user vector.
        item_user = self.user_item.T.tocsr()

        print("Finding nearest games using cosine similarity...")

        n_items = item_user.shape[0]

        if n_items <= 1:
            raise ValueError("Need at least two games to build Item-KNN.")

        n_query = min(self.n_neighbors + 1, n_items)

        model = NearestNeighbors(
            n_neighbors=n_query,
            metric="cosine",
            algorithm="brute",
            n_jobs=-1
        )

        model.fit(item_user)

        distances, indices = model.kneighbors(item_user)

        sim_rows = []
        sim_cols = []
        sim_values = []

        for item_idx in range(n_items):
            count = 0

            for distance, neighbor_idx in zip(
                distances[item_idx], indices[item_idx]
            ):
                if neighbor_idx == item_idx:
                    continue

                similarity = 1.0 - float(distance)

                if similarity <= 0:
                    continue

                sim_rows.append(item_idx)
                sim_cols.append(neighbor_idx)
                sim_values.append(similarity)

                count += 1

                if count >= self.n_neighbors:
                    break

        self.item_similarity = csr_matrix(
            (
                np.asarray(sim_values, dtype=np.float32),
                (
                    np.asarray(sim_rows, dtype=np.int32),
                    np.asarray(sim_cols, dtype=np.int32)
                )
            ),
            shape=(n_items, n_items),
            dtype=np.float32
        )

        print(
            f"Item similarity matrix: {self.item_similarity.shape}, "
            f"{self.item_similarity.nnz:,} similarities"
        )

        return self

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

    model = ItemKNN(n_neighbors=N_NEIGHBORS)
    model.fit(train_val)

    # Cache recommendations because both evaluation settings
    # use the same train + validation exclusion sets.
    cache = {}

    def recommend_fn(user, exclude, k):
        if user not in cache:
            cache[user] = model.recommend(user, exclude, k)
        return cache[user]

    rows = []

    for answer, only_played in [
        ("all games", False),
        ("played games only", True)
    ]:
        print(f"\nEvaluating: {answer}")

        eval_data = make_eval_data(
            train,
            val,
            test,
            which="test",
            only_played=only_played
        )

        result = evaluate(
            recommend_fn,
            eval_data,
            k=10
        )

        rows.append({
            "model": "Item-KNN",
            "answer": answer,
            **result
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
                    "coverage"
                )
            )
        )

        print(f"  Users: {result['n_users']:,}")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)

    pd.DataFrame(rows).to_csv(RESULTS, index=False)

    print(f"\nResults saved to: {RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
