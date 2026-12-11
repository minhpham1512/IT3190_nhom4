
"""s38: Build validation candidates for reranking evaluation.

Fit base recommenders on Train.
Generate candidates excluding games already in Train.
Use Validation only for relevance labels.

Run from project root:
    python -m src.models.reranking.build_validation_dataset
"""

from pathlib import Path
import shutil

import pandas as pd
from sklearn import set_config
from src.evaluate import user_sets

from src.models.hybrid_score import (
    BATCH_SIZE,
    N_CANDIDATES,
    get_batch_scores,
    load_best_weights,
    top_sparse_score_map,
    normalize_score_map,
)

from src.models.reranking.build_dataset import (
    MODEL_NAMES,
    fit_candidate_models,
    build_user_rows,
)

from src.models.reranking.features import (
    add_features,
    build_context,
    FEATURE_COLUMNS,
)


ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

VALIDATION_DIR = PROCESSED / "reranking_validation"
FEATURE_DIR = PROCESSED / "reranking_validation_features"

WRITE_USERS_PER_PART = 512


def prepare_validation_labels(train, validation):
    """Prepare seen items and validation relevance labels."""

    seen_by_user = user_sets(train)

    relevant_all = user_sets(validation)
    relevant_played = user_sets(
        validation,
        only_played=True
    )

    users = list(relevant_all.keys())

    exclude_by_user = {
        user: seen_by_user.get(user, set())
        for user in users
    }

    total_relevant_all = sum(
        len(items)
        for items in relevant_all.values()
    )

    total_relevant_played = sum(
        len(items)
        for items in relevant_played.values()
    )

    return (
        users,
        exclude_by_user,
        relevant_all,
        relevant_played,
        total_relevant_all,
        total_relevant_played,
    )


def write_part(rows, part_number, raw_dir, feature_dir, context):
    """Write raw candidates and engineered features."""

    if not rows:
        return 0

    frame = pd.DataFrame(rows)

    features = add_features(frame, context)

    frame.to_parquet(
        raw_dir / f"part-{part_number:05d}.parquet",
        index=False
    )

    features.to_parquet(
        feature_dir / f"part-{part_number:05d}.parquet",
        index=False
    )

    return len(frame)


def generate_validation_dataset(
    models,
    users,
    exclude_by_user,
    relevant_all,
    relevant_played,
    history,
    raw_dir=VALIDATION_DIR,
    feature_dir=FEATURE_DIR,
):
    """Sinh ứng viên + đặc trưng cho một tập chấm (val hoặc test).

    history - dữ liệu đã fit `models` (train khi chấm val, train + val khi chấm test);
              đặc trưng game/user cũng tính từ đây → không dùng đáp án của tập chấm.
    """

    for directory in (raw_dir, feature_dir):
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir(parents=True, exist_ok=True)

    weights = load_best_weights()
    context = build_context(history)
    print(f"Hybrid weights (best on val): {weights}")

    print(f"\nUsers to process: {len(users):,}")
    print(f"Candidates per model: {N_CANDIDATES}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Output partitions: {raw_dir}")
    print(f"Feature partitions: {feature_dir}")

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

        # Calculate scores one model at a time
        # to reduce peak memory usage.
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

        # Build candidate rows and labels.
        for user in batch_users:

            rows = build_user_rows(
                user,
                batch_score_maps[user],
                relevant_all,
                relevant_played,
                weights,
            )

            pending_rows.extend(rows)

        pending_users += len(batch_users)

        if pending_users >= WRITE_USERS_PER_PART:

            written = write_part(
                pending_rows,
                part_number,
                raw_dir,
                feature_dir,
                context,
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

    # Write remaining users.
    written = write_part(
        pending_rows,
        part_number,
        raw_dir,
        feature_dir,
        context,
    )

    total_rows += written

    print("\nValidation candidate generation completed.")
    print(f"Total candidate rows: {total_rows:,}")
    print(f"Raw output: {raw_dir}")
    print(f"Feature output: {feature_dir}")

    return total_rows


def summarize_validation(
    total_relevant_all,
    total_relevant_played,
):
    """Calculate candidate recall and user coverage."""

    parts = sorted(
        FEATURE_DIR.glob("part-*.parquet")
    )

    if not parts:
        raise RuntimeError(
            "No validation feature partitions were generated."
        )

    total_rows = 0
    candidate_label_all = 0
    candidate_label_played = 0

    users_with_candidates = set()
    users_with_all_positive = set()
    users_with_played_positive = set()

    feature_nan_count = 0

    for path in parts:

        data = pd.read_parquet(path)

        total_rows += len(data)

        candidate_label_all += int(
            data["label_all"].sum()
        )

        candidate_label_played += int(
            data["label_played"].sum()
        )

        users_with_candidates.update(
            data["user_id"].unique()
        )

        users_with_all_positive.update(
            data.loc[
                data["label_all"] == 1,
                "user_id"
            ].unique()
        )

        users_with_played_positive.update(
            data.loc[
                data["label_played"] == 1,
                "user_id"
            ].unique()
        )

        values = data[FEATURE_COLUMNS].to_numpy()

        feature_nan_count += int(
            (~pd.notna(values)).sum()
        )

        del data

    recall_all = (
        candidate_label_all / total_relevant_all
        if total_relevant_all else 0.0
    )

    recall_played = (
        candidate_label_played / total_relevant_played
        if total_relevant_played else 0.0
    )

    print("\n" + "=" * 55)
    print("VALIDATION CANDIDATE SUMMARY")
    print("=" * 55)

    print(f"Partitions: {len(parts):,}")
    print(f"Candidate rows: {total_rows:,}")
    print(f"Users with candidates: {len(users_with_candidates):,}")

    print("\nPositive labels:")
    print(f"label_all: {candidate_label_all:,}")
    print(f"label_played: {candidate_label_played:,}")

    print("\nTotal relevant interactions in Validation:")
    print(f"All games: {total_relevant_all:,}")
    print(f"Played only: {total_relevant_played:,}")

    print("\nCandidate recall:")
    print(f"All games: {recall_all:.4%}")
    print(f"Played only: {recall_played:.4%}")

    print("\nUsers with at least one relevant candidate:")

    print(
        f"All games: {len(users_with_all_positive):,}"
    )

    print(
        f"Played only: {len(users_with_played_positive):,}"
    )

    print("\nFeature validation:")
    print(f"Number of features: {len(FEATURE_COLUMNS)}")
    print(f"Missing feature values: {feature_nan_count:,}")

    if feature_nan_count:
        raise ValueError(
            "Validation features contain missing values."
        )

    print("\nValidation dataset summary completed.")


def main():

    # Reduce temporary memory used by pairwise distance calculations.
    set_config(working_memory=64)

    print("Loading Train and Validation...")

    train = pd.read_parquet(
        PROCESSED / "train.parquet"
    )

    validation = pd.read_parquet(
        PROCESSED / "val.parquet"
    )

    print(f"Train interactions: {len(train):,}")
    print(f"Validation interactions: {len(validation):,}")

    (
        users,
        exclude_by_user,
        relevant_all,
        relevant_played,
        total_relevant_all,
        total_relevant_played,
    ) = prepare_validation_labels(
        train,
        validation
    )

    # Fit base recommenders on Train only.
    print("\nFitting candidate models on full Train...")

    models = fit_candidate_models(train)

    generate_validation_dataset(
        models,
        users,
        exclude_by_user,
        relevant_all,
        relevant_played,
        history=train,
    )

    summarize_validation(
        total_relevant_all,
        total_relevant_played,
    )


if __name__ == "__main__":
    main()
