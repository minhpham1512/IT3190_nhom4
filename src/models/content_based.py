"""Content-Based Filtering recommender for Steam games.

Run from project root:
    python -m src.models.content_based
"""

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import load_npz
from sklearn.feature_extraction.text import TfidfTransformer

from src.evaluate import evaluate, make_eval_data
from src.tuning import save_recs


ROOT = Path(__file__).resolve().parents[2]
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "reports" / "content_based_results.csv"

TOP_K = 10
BATCH_SIZE = 256


class ContentBased:
    """Recommend games based on tag similarity to user profiles."""

    def __init__(self, batch_size=256):
        self.batch_size = batch_size

        self.user_ids = None
        self.user_to_idx = None

        self.item_ids = None
        self.item_to_idx = None

        self.item_tfidf = None
        self.user_profiles = None
        self.recommendations = {}

    def fit(self, train):
        """Build TF-IDF game vectors and user preference profiles."""

        print("Loading game-tag matrix...")

        tag_matrix = load_npz(PROCESSED / "game_tags.npz").tocsr()
        tag_rows = pd.read_parquet(
            PROCESSED / "game_tags_rows.parquet"
        )

        if tag_matrix.shape[0] != len(tag_rows):
            raise ValueError(
                "Tag matrix row count does not match game_tags_rows."
            )

        tag_item_ids = tag_rows["id"].to_numpy()

        tag_item_to_row = {
            item_id: idx
            for idx, item_id in enumerate(tag_item_ids)
        }

        print(f"Tag matrix shape: {tag_matrix.shape}")

        # Only use games available in the training catalog.
        self.item_ids = np.sort(train["item_id"].unique())

        tag_row_indices = []
        valid_item_ids = []

        for item_id in self.item_ids:
            tag_row = tag_item_to_row.get(item_id)

            if tag_row is not None:
                tag_row_indices.append(tag_row)
                valid_item_ids.append(item_id)

        self.item_ids = np.asarray(valid_item_ids)

        self.item_to_idx = {
            item_id: idx
            for idx, item_id in enumerate(self.item_ids)
        }

        # IDF chỉ học trên game của tập fit (chống rò rỉ: mọi thứ "học" chỉ fit trên train).
        print("Building TF-IDF game vectors...")

        transformer = TfidfTransformer()
        self.item_tfidf = transformer.fit_transform(
            tag_matrix[tag_row_indices]
        ).tocsr()

        print(
            f"Games with tags in train catalog: "
            f"{len(self.item_ids):,}"
        )

        # Map users and games to matrix indices.
        user_codes, self.user_ids = pd.factorize(
            train["user_id"], sort=True
        )
        self.user_ids = np.asarray(self.user_ids)

        self.user_to_idx = {
            user_id: idx
            for idx, user_id in enumerate(self.user_ids)
        }

        user_item_indices = train["item_id"].map(self.item_to_idx)

        valid = user_item_indices.notna()

        rows = user_codes[valid.to_numpy()]
        cols = user_item_indices[valid].to_numpy(dtype=np.int32)
        values = train.loc[valid, "score"].to_numpy(
            dtype=np.float32
        )

        from scipy.sparse import csr_matrix

        user_item = csr_matrix(
            (
                values,
                (rows, cols)
            ),
            shape=(len(self.user_ids), len(self.item_ids)),
            dtype=np.float32
        )

        user_item.sum_duplicates()

        print("Building user preference profiles...")

        # Each user profile is a weighted sum of the TF-IDF
        # vectors of games in their training history.
        self.user_profiles = (
            user_item @ self.item_tfidf
        ).tocsr()

        from sklearn.preprocessing import normalize

        self.user_profiles = normalize(
            self.user_profiles,
            norm="l2",
            axis=1
        ).tocsr()

        print(
            f"User profiles shape: {self.user_profiles.shape}"
        )

        return self

    def build_recommendations(self, exclude_by_user, k=10):
        """Calculate recommendations in batches to control memory."""

        print("Calculating recommendations in batches...")

        user_list = list(exclude_by_user.keys())
        total_users = len(user_list)

        for start in range(0, total_users, self.batch_size):
            batch_users = user_list[start:start + self.batch_size]

            user_indices = [
                self.user_to_idx.get(user)
                for user in batch_users
            ]

            # Unknown users receive no recommendations.
            known_positions = [
                pos for pos, idx in enumerate(user_indices)
                if idx is not None
            ]

            if not known_positions:
                for user in batch_users:
                    self.recommendations[user] = []
                continue

            known_indices = [
                user_indices[pos] for pos in known_positions
            ]

            batch_profiles = self.user_profiles[known_indices]

            # Shape: batch_size x number_of_train_games.
            batch_scores = (
                batch_profiles @ self.item_tfidf.T
            )

            for row, position in enumerate(known_positions):
                user = batch_users[position]

                scores = np.asarray(
                    batch_scores.getrow(row).toarray()
                ).ravel()

                excluded = exclude_by_user[user]

                excluded_indices = [
                    self.item_to_idx[item]
                    for item in excluded
                    if item in self.item_to_idx
                ]

                if excluded_indices:
                    scores[excluded_indices] = 0.0

                candidates = np.flatnonzero(scores > 0)

                if len(candidates) == 0:
                    self.recommendations[user] = []
                    continue

                if len(candidates) > k:
                    selected = np.argpartition(
                        scores[candidates], -k
                    )[-k:]

                    candidates = candidates[selected]

                order = np.lexsort(
                    (
                        self.item_ids[candidates],
                        -scores[candidates]
                    )
                )

                top_indices = candidates[order[:k]]

                self.recommendations[user] = (
                    self.item_ids[top_indices].tolist()
                )

            # Unknown users in this batch.
            for pos, user in enumerate(batch_users):
                if user_indices[pos] is None:
                    self.recommendations[user] = []

            done = min(start + len(batch_users), total_users)

            print(f"  Processed {done:,}/{total_users:,} users")

        return self.recommendations

    def recommend(self, user, exclude, k=10):
        """Return precomputed top-k recommendations."""

        # Recommendations are precomputed using the same exclusion
        # sets as the evaluator.
        return self.recommendations.get(user, [])[:k]


def main():
    print("Loading processed data...")

    train = pd.read_parquet(PROCESSED / "train.parquet")
    val = pd.read_parquet(PROCESSED / "val.parquet")
    test = pd.read_parquet(PROCESSED / "test.parquet")

    train_val = pd.concat(
        [train, val],
        ignore_index=True
    )

    print(f"Train interactions: {len(train):,}")
    print(f"Validation interactions: {len(val):,}")
    print(f"Train + Validation: {len(train_val):,}")

    model = ContentBased(batch_size=BATCH_SIZE)
    model.fit(train_val)

    eval_all = make_eval_data(
        train,
        val,
        test,
        which="test",
        only_played=False
    )

    model.build_recommendations(
        eval_all["exclude"],
        k=TOP_K
    )
    save_recs("content_based", model.recommendations)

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
            model.recommend,
            eval_data,
            k=TOP_K
        )

        rows.append({
            "model": "Content-Based",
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

    pd.DataFrame(rows).to_csv(
        RESULTS,
        index=False
    )

    print("Results saved to: reports/content_based_results.csv")


if __name__ == "__main__":
    main()
