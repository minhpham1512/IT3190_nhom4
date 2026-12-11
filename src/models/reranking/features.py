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

# Đặc trưng ngữ cảnh: thông tin MỚI mà điểm/thứ hạng của 3 mô hình gốc không có.
# Tính từ đúng "lịch sử" dùng để fit mô hình gốc (inner-train / train / train + val)
# → không rò rỉ đáp án của tập đang chấm.
ITEM_CONTEXT_COLUMNS = [
    "item_log_owners",        # log1p(số người sở hữu): độ phổ biến (Most Popular rất mạnh)
    "item_play_rate",         # tỉ lệ người sở hữu đã mở game (game tặng/miễn phí thường thấp)
    "item_log_median_hours",  # log1p(trung vị giờ chơi của người đã mở)
    "item_log_price",         # log1p(giá USD), thiếu giá → trung vị
    "item_is_free",
    "item_release_year",      # thiếu năm → trung vị
]

USER_CONTEXT_COLUMNS = [
    "user_log_n_games",       # log1p(số game trong thư viện)
    "user_log_total_hours",   # log1p(tổng giờ chơi)
    "user_play_rate",         # tỉ lệ game đã mở
]

CONTEXT_COLUMNS = ITEM_CONTEXT_COLUMNS + USER_CONTEXT_COLUMNS

FEATURE_COLUMNS = FEATURE_COLUMNS + CONTEXT_COLUMNS

LABEL_COLUMNS = [
    "label_all",
    "label_played",
]


def build_context(history):
    """Bảng đặc trưng game và user tính từ dữ liệu lịch sử.

    Input:  history - bảng tương tác dùng để fit mô hình gốc
                      (cột user_id, item_id, playtime_forever, played)
    Output: (item_context, user_context) - DataFrame index là id dạng chuỗi
    """
    data = history[["user_id", "item_id", "playtime_forever", "played"]].copy()
    data["user_id"] = data["user_id"].astype(str)
    data["item_id"] = data["item_id"].astype(str)
    data["hours"] = data["playtime_forever"] / 60.0

    items = data.groupby("item_id").agg(
        owners=("user_id", "size"),
        play_rate=("played", "mean"),
    )
    median_hours = data[data["played"]].groupby("item_id")["hours"].median()
    items["median_hours"] = median_hours.reindex(items.index).fillna(0.0)

    item_context = pd.DataFrame(index=items.index)
    item_context["item_log_owners"] = np.log1p(items["owners"])
    item_context["item_play_rate"] = items["play_rate"]
    item_context["item_log_median_hours"] = np.log1p(items["median_hours"])

    # Thông tin catalog (giá, năm phát hành) từ steam_games; điền thiếu bằng trung vị
    # của các game có trong lịch sử.
    games = pd.read_parquet(
        PROCESSED / "games_clean.parquet",
        columns=["id", "price", "is_free", "release_date"],
    ).drop_duplicates("id").set_index("id")
    games = games.reindex(item_context.index)

    price = games["price"]
    item_context["item_log_price"] = np.log1p(price.fillna(price.median()))
    item_context["item_is_free"] = games["is_free"].fillna(False).astype(np.float32)

    year = pd.to_datetime(games["release_date"], errors="coerce").dt.year
    item_context["item_release_year"] = year.fillna(year.median())

    users = data.groupby("user_id").agg(
        n_games=("item_id", "size"),
        total_hours=("hours", "sum"),
        play_rate=("played", "mean"),
    )
    user_context = pd.DataFrame(index=users.index)
    user_context["user_log_n_games"] = np.log1p(users["n_games"])
    user_context["user_log_total_hours"] = np.log1p(users["total_hours"])
    user_context["user_play_rate"] = users["play_rate"]

    return item_context.astype(np.float32), user_context.astype(np.float32)


def add_context(result, context):
    """Ghép đặc trưng game theo item_id và đặc trưng user theo user_id."""
    item_context, user_context = context

    item_values = item_context.reindex(result["item_id"].astype(str))
    user_values = user_context.reindex(result["user_id"].astype(str))

    for column in ITEM_CONTEXT_COLUMNS:
        # Game không có trong lịch sử (không xảy ra với ứng viên của mô hình gốc) → trung vị.
        result[column] = item_values[column].fillna(item_context[column].median()).to_numpy()

    for column in USER_CONTEXT_COLUMNS:
        result[column] = user_values[column].fillna(user_context[column].median()).to_numpy()

    return result


def add_features(data, context):
    """Create numeric features from candidate scores, ranks and game/user context."""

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
    # 4. Game/user context features
    # --------------------------------------------------

    result = add_context(result, context)

    # --------------------------------------------------
    # 5. Data types
    # --------------------------------------------------

    for column in FEATURE_COLUMNS:
        result[column] = result[column].astype(
            np.float32
        )

    return result


def process_dataset():
    """Thêm đặc trưng cho tập học reranker; ngữ cảnh tính từ inner-train (s35)."""

    # Import tại đây để tránh vòng import (build_dataset không cần features).
    from src.models.reranking.build_dataset import split_inner_train

    train = pd.read_parquet(PROCESSED / "train.parquet")
    inner_train, _ = split_inner_train(train)
    context = build_context(inner_train)
    del train, inner_train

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

        features = add_features(data, context)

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