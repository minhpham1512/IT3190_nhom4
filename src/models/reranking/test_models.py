"""s39b: Chấm reranker trên test ĐÚNG MỘT LẦN.

Quy trình (giống mọi mô hình GĐ5):
    1. Chọn reranker tốt nhất trên VAL cho từng nhãn (kết quả s39:
       reports/reranking/s39_validation_results.csv):
         label_all    → dùng cho cách chấm "all games"
         label_played → dùng cho cách chấm "played games only"
    2. Fit lại 3 mô hình sinh ứng viên trên train + val, sinh ứng viên cho user test
       (loại game train + val), tính đặc trưng với ngữ cảnh từ train + val.
    3. Reranker (đã học trên inner-train/holdout ở s35–s37) chấm điểm ứng viên,
       lấy top-10, chấm bằng bộ chấm chung.

Run from project root:
    python -m src.models.reranking.test_models
"""

from pathlib import Path

import pandas as pd

from src.evaluate import make_eval_data
from src.tuning import evaluate_recs, format_metrics, load_splits, save_recs
from src.models.reranking.build_dataset import fit_candidate_models
from src.models.reranking.build_validation_dataset import generate_validation_dataset
from src.models.reranking.evaluate_models import (
    MODEL_NAMES,
    build_recommendations,
    load_models,
)


ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"

TEST_DIR = PROCESSED / "reranking_test"
TEST_FEATURE_DIR = PROCESSED / "reranking_test_features"
VALIDATION_RESULTS = REPORTS / "reranking" / "s39_validation_results.csv"
TEST_RESULTS = REPORTS / "reranking_results.csv"

# Nhãn huấn luyện ứng với từng cách chấm đáp án.
TARGET_OF_ANSWER = {
    "all games": "label_all",
    "played games only": "label_played",
}


def choose_models():
    """Reranker có NDCG@10 trên val cao nhất cho từng nhãn (chỉ xét RF, MLP, NB)."""

    if not VALIDATION_RESULTS.exists():
        raise FileNotFoundError(
            f"Chưa có {VALIDATION_RESULTS.relative_to(ROOT)}: "
            "chạy python -m src.models.reranking.evaluate_models trước."
        )

    results = pd.read_csv(VALIDATION_RESULTS)
    chosen = {}

    for target in TARGET_OF_ANSWER.values():
        subset = results[
            (results["target"] == target)
            & results["model"].isin(MODEL_NAMES)
        ].reset_index(drop=True)
        best = subset.loc[subset["ndcg"].idxmax()]
        hybrid = results[
            (results["target"] == target) & (results["model"] == "hybrid_wsf")
        ]["ndcg"].iloc[0]
        chosen[target] = best["model"]
        print(
            f"{target}: chọn {best['model']} (val NDCG {best['ndcg']:.4f}; "
            f"hybrid WSF trên cùng tập ứng viên {hybrid:.4f})"
        )

    return chosen


def main():
    chosen = choose_models()

    train, val, test, train_val = load_splits()

    data_all = make_eval_data(train, val, test, which="test", only_played=False)
    data_played = make_eval_data(train, val, test, which="test", only_played=True)

    # 1. Ứng viên + đặc trưng cho test từ mô hình fit trên train + val.
    print("\nFitting candidate models on train + validation...")
    candidate_models = fit_candidate_models(train_val)

    generate_validation_dataset(
        candidate_models,
        list(data_all["relevant"]),
        data_all["exclude"],
        data_all["relevant"],
        data_played["relevant"],
        history=train_val,
        raw_dir=TEST_DIR,
        feature_dir=TEST_FEATURE_DIR,
    )
    del candidate_models

    # 2. Reranker chấm điểm ứng viên, lấy top-10.
    print("\nScoring test candidates with rerankers...")
    recommendations = build_recommendations(load_models(), TEST_FEATURE_DIR)

    rows = []

    for answer, eval_data in [("all games", data_all), ("played games only", data_played)]:
        target = TARGET_OF_ANSWER[answer]
        model_name = chosen[target]

        result = evaluate_recs(recommendations[target][model_name], eval_data)
        # reranker_all / reranker_played: mỗi nhãn một mô hình nên lưu riêng cho GĐ7.
        save_recs(f"reranker_{target.removeprefix('label_')}", recommendations[target][model_name])
        rows.append({
            "model": "Reranker",
            "variant": model_name,
            "answer": answer,
            **result,
        })
        print(f"Test ({answer}, {model_name}): {format_metrics(result)}")

        # Kiểm tra: hybrid WSF xếp trên cùng tập ứng viên phải gần kết quả hybrid_score.py.
        check = evaluate_recs(recommendations[target]["hybrid_wsf"], eval_data)
        print(f"  (kiểm tra) hybrid WSF trên cùng ứng viên: NDCG {check['ndcg']:.4f}")

    pd.DataFrame(rows).to_csv(TEST_RESULTS, index=False)
    print(f"\nSaved: {TEST_RESULTS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
