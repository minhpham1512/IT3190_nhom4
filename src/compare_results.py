
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"

FILES = [
    "baseline_results_final.csv",
    "user_knn_results.csv",
    "item_knn_results.csv",
    "content_based_results.csv",
    "association_rules_results.csv",
    "kmeans_results.csv",
    "hybrid_score_optimize_results.csv",
]

METRICS = [
    "precision",
    "recall",
    "ndcg",
    "hit_rate",
    "coverage",
    "n_users",
]

META = [
    "variant",
    "n_clusters",
    "config",
    "weights",
]

ANSWERS = [
    "all games",
    "played games only",
]


def load_results(filename):
    path = REPORTS / filename

    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

    df = pd.read_csv(path)

    required = ["model", "answer"] + METRICS
    missing = [col for col in required if col not in df.columns]

    if missing:
        raise ValueError(
            f"{filename} is missing columns: {missing}"
        )

    columns = (
        ["model", "answer"]
        + [col for col in META if col in df.columns]
        + METRICS
    )

    df = df[columns].copy()

    # Chuẩn hóa tên nhóm đánh giá.
    df["answer"] = df["answer"].replace({
        "tất cả game": "all games",
        "chỉ game đã mở": "played games only",
    })

    # Kiểm tra giá trị thiếu.
    if df[required].isna().any().any():
        raise ValueError(
            f"{filename} contains missing required values"
        )

    # Chuyển metric sang kiểu số.
    for metric in METRICS:
        df[metric] = pd.to_numeric(
            df[metric],
            errors="raise"
        )

    # Kiểm tra miền giá trị.
    for metric in METRICS[:-1]:
        if not df[metric].between(0, 1).all():
            raise ValueError(
                f"{filename}: invalid values in {metric}"
            )

    if (df["n_users"] <= 0).any():
        raise ValueError(
            f"{filename}: n_users must be positive"
        )

    # Kiểm tra hai nhóm đánh giá.
    if set(df["answer"]) != set(ANSWERS):
        raise ValueError(
            f"{filename}: unexpected answer groups"
        )

    # Mỗi model chỉ được xuất hiện một lần trong mỗi nhóm.
    if df.duplicated(["model", "answer"]).any():
        raise ValueError(
            f"{filename}: duplicated model-answer rows"
        )

    df["source_file"] = filename

    return df


def main():
    frames = [
        load_results(filename)
        for filename in FILES
    ]

    result = pd.concat(frames, ignore_index=True)

    # Kiểm tra trùng mô hình giữa các file.
    if result.duplicated(["model", "answer"]).any():
        duplicated = result[
            result.duplicated(
                ["model", "answer"],
                keep=False
            )
        ]

        raise ValueError(
            "Duplicated model-answer rows:\n"
            + duplicated[
                ["model", "answer", "source_file"]
            ].to_string(index=False)
        )

    # Kiểm tra mỗi nhóm có đủ 9 mô hình.
    expected_models = 9

    for answer in ANSWERS:
        count = (result["answer"] == answer).sum()

        if count != expected_models:
            raise ValueError(
                f"{answer}: expected {expected_models} rows, "
                f"got {count}"
            )

    # Sắp xếp theo nhóm và NDCG giảm dần.
    answer_order = {
        "all games": 0,
        "played games only": 1,
    }

    result["_order"] = result["answer"].map(answer_order)

    result = result.sort_values(
        ["_order", "ndcg"],
        ascending=[True, False],
    ).drop(columns="_order")

    # Xuất bảng tổng hợp.
    output = REPORTS / "final_comparison.csv"
    result.to_csv(output, index=False)

    all_games = result[
        result["answer"] == "all games"
    ]

    played = result[
        result["answer"] == "played games only"
    ]

    all_games.to_csv(
        REPORTS / "final_comparison_all.csv",
        index=False,
    )

    played.to_csv(
        REPORTS / "final_comparison_played.csv",
        index=False,
    )

    # In kết quả.
    for title, df in [
        ("ALL GAMES", all_games),
        ("PLAYED GAMES ONLY", played),
    ]:
        print(f"\n=== FINAL COMPARISON: {title} ===")

        print(
            df[["model"] + METRICS].to_string(index=False)
        )

        print(f"\n=== BEST MODEL BY METRIC: {title} ===")

        for metric in METRICS[:-1]:
            best = df.loc[df[metric].idxmax()]

            print(
                f"{metric:12s}: "
                f"{best['model']} ({best[metric]:.6f})"
            )

    print("\nSaved:", output)
    print("Saved: final_comparison_all.csv")
    print("Saved: final_comparison_played.csv")


if __name__ == "__main__":
    main()
