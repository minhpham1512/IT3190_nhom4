"""s35: Build training candidates for learning-to-rank.

Run from project root:
    python -m src.models.reranking.build_dataset
"""

from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from src.evaluate import user_sets
from src.models.user_knn import UserKNN
from src.models.item_knn import ItemKNN
from src.models.content_based import ContentBased

from src.models.hybrid_score import (
    BATCH_SIZE,
    N_CANDIDATES,
    get_batch_scores,
    load_best_weights,
    load_neighbors,
    top_sparse_score_map,
    normalize_score_map,
)


ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

OUTPUT_DIR = PROCESSED / "reranking_train"

RANDOM_SEED = 42
HOLDOUT_RATIO = 0.10
WRITE_USERS_PER_PART = 512

MODEL_NAMES = (
    "user_knn",
    "item_knn",
    "content_based",
)


def split_inner_train(train):
    """Split Train into inner-train and inner-holdout per user."""

    rng = np.random.default_rng(RANDOM_SEED)
    holdout_mask = np.zeros(len(train), dtype=bool)

    groups = train.groupby(
        "user_id",
        observed=True
    ).indices

    eligible_users = 0

    for user, positions in groups.items():

        n = len(positions)

        # Need at least one interaction on each side.
        if n < 2:
            continue

        n_holdout = max(
            1,
            int(round(n * HOLDOUT_RATIO))
        )

        n_holdout = min(n_holdout, n - 1)

        selected = rng.choice(
            positions,
            size=n_holdout,
            replace=False
        )

        holdout_mask[selected] = True
        eligible_users += 1

    inner_train = train.iloc[~holdout_mask].reset_index(drop=True)
    inner_holdout = train.iloc[holdout_mask].reset_index(drop=True)

    print(f"Eligible users: {eligible_users:,}")
    print(f"Inner-train interactions: {len(inner_train):,}")
    print(f"Inner-holdout interactions: {len(inner_holdout):,}")

    return inner_train, inner_holdout


def fit_candidate_models(data):
    """Fit 3 mô hình sinh ứng viên với số láng giềng đã chọn trên val."""

    neighbors = load_neighbors()

    print(f"Fitting User-KNN (K={neighbors['user_knn']})...")
    user_model = UserKNN(n_neighbors=neighbors["user_knn"]).fit(data)

    print(f"Fitting Item-KNN (K={neighbors['item_knn']})...")
    item_model = ItemKNN(n_neighbors=neighbors["item_knn"]).fit(data)

    print("Fitting Content-Based...")
    content_model = ContentBased(batch_size=BATCH_SIZE).fit(data)

    return {
        "user_knn": user_model,
        "item_knn": item_model,
        "content_based": content_model,
    }


def get_rank_map(score_map):
    """Convert a score map into item -> rank."""

    ranked = sorted(
        score_map.items(),
        key=lambda pair: (-pair[1], pair[0])
    )

    return {
        item: rank
        for rank, (item, score) in enumerate(ranked, start=1)
    }


def build_user_rows(
    user,
    score_maps,
    holdout_all,
    holdout_played,
    weights,
):
    """Build feature rows for all candidates of one user.

    weights - bộ trọng số hybrid tốt nhất trên val (load_best_weights()).
    """

    candidates = set()

    for model_name in MODEL_NAMES:
        candidates.update(
            score_maps[model_name].keys()
        )

    if not candidates:
        return []

    rank_maps = {
        model_name: get_rank_map(score_maps[model_name])
        for model_name in MODEL_NAMES
    }

    hybrid_scores = {}

    for item in candidates:
        score = 0.0

        for model_name, weight in weights.items():
            score += (
                weight
                * score_maps[model_name].get(item, 0.0)
            )

        hybrid_scores[item] = score

    hybrid_ranked = sorted(
        hybrid_scores.items(),
        key=lambda pair: (-pair[1], pair[0])
    )

    hybrid_ranks = {
        item: rank
        for rank, (item, score) in enumerate(
            hybrid_ranked,
            start=1
        )
    }

    rows = []

    for item in candidates:

        user_score = score_maps["user_knn"].get(item, 0.0)
        item_score = score_maps["item_knn"].get(item, 0.0)
        content_score = score_maps["content_based"].get(item, 0.0)

        n_sources = sum([
            user_score > 0,
            item_score > 0,
            content_score > 0,
        ])

        rows.append({
            "user_id": user,
            "item_id": item,

            "user_knn_score": user_score,
            "item_knn_score": item_score,
            "content_score": content_score,
            "hybrid_score": hybrid_scores[item],

            "user_knn_rank": rank_maps["user_knn"].get(
                item, N_CANDIDATES + 1
            ),
            "item_knn_rank": rank_maps["item_knn"].get(
                item, N_CANDIDATES + 1
            ),
            "content_rank": rank_maps["content_based"].get(
                item, N_CANDIDATES + 1
            ),
            "hybrid_rank": hybrid_ranks[item],

            "n_sources": n_sources,

            "label_all": int(
                item in holdout_all.get(user, set())
            ),
            "label_played": int(
                item in holdout_played.get(user, set())
            ),
        })

    return rows


def write_part(rows, part_number):
    """Write one manageable Parquet partition."""

    if not rows:
        return 0

    output_path = OUTPUT_DIR / (
        f"part-{part_number:05d}.parquet"
    )

    frame = pd.DataFrame(rows)

    frame.to_parquet(
        output_path,
        index=False
    )

    return len(frame)


def generate_dataset(models, inner_train, inner_holdout):
    """Generate candidate features and holdout labels."""

    seen_by_user = user_sets(inner_train)
    weights = load_best_weights()
    print(f"Hybrid weights (best on val): {weights}")

    holdout_all = user_sets(inner_holdout)
    holdout_played = user_sets(
        inner_holdout,
        only_played=True
    )

    # Only users with at least one held-out interaction.
    users = list(holdout_all.keys())

    exclude_by_user = {
        user: seen_by_user.get(user, set())
        for user in users
    }

    print(f"\nUsers to process: {len(users):,}")
    print(f"Candidates per model: {N_CANDIDATES}")
    print(f"Batch size: {BATCH_SIZE}")

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    pending_rows = []
    pending_users = 0

    part_number = 0
    total_rows = 0

    for start in range(0, len(users), BATCH_SIZE):

        batch_users = users[start:start + BATCH_SIZE]

        batch_score_maps = {
            user: {
                name: {}
                for name in MODEL_NAMES
            }
            for user in batch_users
        }

        # Calculate scores one model at a time.
        for model_name in MODEL_NAMES:

            model = models[model_name]

            score_matrix, valid_positions = get_batch_scores(
                model,
                model_name,
                batch_users
            )

            if score_matrix is None:
                continue

            item_ids = model.item_ids

            for row_idx, batch_pos in enumerate(valid_positions):

                user = batch_users[batch_pos]
                exclude = exclude_by_user[user]

                score_map = top_sparse_score_map(
                    score_matrix.getrow(row_idx),
                    item_ids,
                    exclude,
                    N_CANDIDATES
                )

                batch_score_maps[user][model_name] = (
                    normalize_score_map(score_map)
                )

            del score_matrix

        # Convert score maps into feature rows.
        for user in batch_users:

            rows = build_user_rows(
                user,
                batch_score_maps[user],
                holdout_all,
                holdout_played,
                weights,
            )

            pending_rows.extend(rows)

        pending_users += len(batch_users)

        # Write in chunks to avoid keeping the full dataset in RAM.
        if pending_users >= WRITE_USERS_PER_PART:

            written = write_part(
                pending_rows,
                part_number
            )

            total_rows += written
            part_number += 1

            pending_rows = []
            pending_users = 0

        done = min(
            start + len(batch_users),
            len(users)
        )

        print(
            f"Processed {done:,}/{len(users):,} users "
            f"({done / len(users):.1%})"
        )

    # Write remaining rows.
    written = write_part(
        pending_rows,
        part_number
    )
    total_rows += written

    print("\nDataset generation completed.")
    print(f"Total candidate rows: {total_rows:,}")
    print(f"Output directory: {OUTPUT_DIR}")

    return total_rows


def print_dataset_summary():
    """Read partitions one at a time to reduce memory usage."""

    part_files = sorted(OUTPUT_DIR.glob("part-*.parquet"))

    total_rows = 0
    total_users = 0
    total_label_all = 0
    total_label_played = 0

    user_counts = []
    unique_items = set()
    first_part = None

    for part_path in part_files:

        data = pd.read_parquet(part_path)

        if first_part is None:
            first_part = data.head()

        total_rows += len(data)
        total_users += data["user_id"].nunique()

        total_label_all += int(data["label_all"].sum())
        total_label_played += int(data["label_played"].sum())

        user_counts.extend(
            data.groupby("user_id", observed=True)
            .size()
            .tolist()
        )

        unique_items.update(data["item_id"].unique())

        del data

    print("\nDataset summary:")
    print(f"Rows: {total_rows:,}")
    print(f"Users: {total_users:,}")
    print(f"Unique candidate games: {len(unique_items):,}")

    print("\nPositive labels:")
    print(f"label_all: {total_label_all:,}")
    print(f"label_played: {total_label_played:,}")

    if total_rows > 0:
        print("\nPositive ratios:")
        print(f"label_all: {total_label_all / total_rows:.4%}")
        print(f"label_played: {total_label_played / total_rows:.4%}")

    print("\nCandidates per user:")
    print(pd.Series(user_counts).describe().to_string())

    print("\nFeature sample:")
    if first_part is not None:
        print(first_part.to_string(index=False))


def main():

    print("Loading Train...")
    train = pd.read_parquet(
        PROCESSED / "train.parquet"
    )

    print(f"Train interactions: {len(train):,}")

    inner_train, inner_holdout = split_inner_train(train)

    models = fit_candidate_models(inner_train)

    generate_dataset(
        models,
        inner_train,
        inner_holdout
    )

    print_dataset_summary()


if __name__ == "__main__":
    main()