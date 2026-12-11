"""s36: Feature engineering for reranking candidates.

Run from project root:
    python -m src.models.reranking.features
"""

from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from src.models.hybrid_score import N_CANDIDATES


ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

INPUT_DIR = PROCESSED / "reranking_train"
OUTPUT_DIR = PROCESSED / "reranking_train_features"

# Hợp ứng viên của 3 mô hình có tối đa 3 * N_CANDIDATES game.
MAX_HYBRID_RANK = 3 * N_CANDIDATES

SCORE_COLUMNS = [
    "user_knn_score",
    "item_knn_score",
    "content_score",
]

RANK_COLUMNS = [
    "user_knn_rank",
    "item_knn_rank",
    "content_rank",
    "hybrid_rank",
]

FEATURE_COLUMNS = [
    "user_knn_score",
    "item_knn_score",
    "content_score",
    "hybrid_score",

    "user_knn_rank_strength",
    "item_knn_rank_strength",
    "content_rank_strength",
    "hybrid_rank_strength",

    "user_knn_present",
    "item_knn_present",
    "content_present",
    "n_sources",

    "max_score",
    "mean_present_score",
    "std_present_score",
]

LABEL_COLUMNS = [
    "label_all",
    "label_played",
]


def add_features(data):
    """Create numeric features from candidate scores and ranks."""

    result = data[
        ["user_id", "item_id"] + SCORE_COLUMNS
        + ["hybrid_score", "n_sources"]
        + RANK_COLUMNS
        + LABEL_COLUMNS
    ].copy()

    # --------------------------------------------------
    # 1. Rank strength
    # Model ranks: 1..N_CANDIDATES, N_CANDIDATES + 1 means absent.
    # Hybrid rank: 1..3 * N_CANDIDATES over the union candidate pool.
    # --------------------------------------------------

    for rank_col in [
        "user_knn_rank",
        "item_knn_rank",
        "content_rank",
    ]:

        feature_name = rank_col.replace(
            "_rank",
            "_rank_strength"
        )

        result[feature_name] = (
            (N_CANDIDATES + 1 - data[rank_col].astype(np.float32))
            / N_CANDIDATES
        ).clip(0.0, 1.0)

    result["hybrid_rank_strength"] = (
        (MAX_HYBRID_RANK - data["hybrid_rank"].astype(np.float32))
        / (MAX_HYBRID_RANK - 1)
    ).clip(0.0, 1.0)
    
    # --------------------------------------------------
    # 2. Model presence indicators
    # --------------------------------------------------

    result["user_knn_present"] = (
        data["user_knn_rank"] <= N_CANDIDATES
    ).astype(np.float32)

    result["item_knn_present"] = (
        data["item_knn_rank"] <= N_CANDIDATES
    ).astype(np.float32)

    result["content_present"] = (
        data["content_rank"] <= N_CANDIDATES
    ).astype(np.float32)

    # --------------------------------------------------
    # 3. Aggregate score features
    # --------------------------------------------------

    scores = data[SCORE_COLUMNS].to_numpy(
        dtype=np.float32
    )

    present = np.column_stack([
        data["user_knn_rank"].to_numpy() <= N_CANDIDATES,
        data["item_knn_rank"].to_numpy() <= N_CANDIDATES,
        data["content_rank"].to_numpy() <= N_CANDIDATES,
    ])

    masked_scores = np.where(
        present,
        scores,
        np.nan
    )

    result["max_score"] = np.nanmax(
        masked_scores,
        axis=1
    ).astype(np.float32)

    result["mean_present_score"] = np.nanmean(
        masked_scores,
        axis=1
    ).astype(np.float32)

    # Calculate standard deviation over scores from
    # models that actually suggested the candidate.
    counts = present.sum(axis=1)

    means = np.nan_to_num(
        result["mean_present_score"].to_numpy(),
        nan=0.0
    )

    differences = np.where(
        present,
        scores - means[:, None],
        0.0
    )

    variances = (
        (differences ** 2).sum(axis=1)
        / np.maximum(counts, 1)
    )

    result["std_present_score"] = np.sqrt(
        variances
    ).astype(np.float32)

    # --------------------------------------------------
    # 4. Data types
    # --------------------------------------------------

    for column in FEATURE_COLUMNS:
        result[column] = result[column].astype(
            np.float32
        )

    return result


def process_dataset():

    input_parts = sorted(
        INPUT_DIR.glob("part-*.parquet")
    )

    if not input_parts:
        raise FileNotFoundError(
            f"No Parquet partitions found in {INPUT_DIR}"
        )

    if OUTPUT_DIR.exists():
        shutil.rmtree(OUTPUT_DIR)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    total_rows = 0

    print(f"Input partitions: {len(input_parts)}")

    for index, input_path in enumerate(input_parts):

        data = pd.read_parquet(input_path)

        features = add_features(data)

        output_path = OUTPUT_DIR / input_path.name

        features.to_parquet(
            output_path,
            index=False
        )

        total_rows += len(features)

        print(
            f"Processed {index + 1}/{len(input_parts)}: "
            f"{len(features):,} rows"
        )

        del data
        del features

    print("\nFeature engineering completed.")
    print(f"Total rows: {total_rows:,}")
    print(f"Number of features: {len(FEATURE_COLUMNS)}")
    print(f"Output: {OUTPUT_DIR}")


def check_features():

    parts = sorted(
        OUTPUT_DIR.glob("part-*.parquet")
    )

    if not parts:
        raise FileNotFoundError(
            f"No output partitions found in {OUTPUT_DIR}"
        )

    sample = pd.read_parquet(parts[0])

    print("\nFeature columns:")
    print(FEATURE_COLUMNS)

    print("\nFeature dtypes:")
    print(sample[FEATURE_COLUMNS].dtypes)

    print("\nFeature statistics:")
    print(sample[FEATURE_COLUMNS].describe().to_string())

    print("\nLabel distribution in first partition:")
    print(sample[LABEL_COLUMNS].sum().to_string())

    print("\nSample:")
    print(
        sample[
            ["user_id", "item_id"]
            + FEATURE_COLUMNS
            + LABEL_COLUMNS
        ].head().to_string(index=False)
    )

    # Basic validity checks.
    values = sample[FEATURE_COLUMNS].to_numpy()

    if not np.isfinite(values).all():
        raise ValueError(
            "Found NaN or infinite values in features."
        )

    if sample["n_sources"].min() < 1:
        raise ValueError("Invalid n_sources value.")

    if sample["n_sources"].max() > 3:
        raise ValueError("n_sources cannot exceed 3.")

    print("\nFeature validation passed.")


def main():
    process_dataset()
    check_features()


if __name__ == "__main__":
    main()