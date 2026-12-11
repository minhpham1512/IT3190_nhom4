
"""s39: Evaluate reranking models on the Validation set.

Uses the six models trained in s37.
Compares them with the original Hybrid WSF ranking.

Run from project root:
    python -m src.models.reranking.evaluate_models
"""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.evaluate import user_sets, evaluate

from src.models.reranking.features import FEATURE_COLUMNS


ROOT = Path(__file__).resolve().parents[3]
PROCESSED = ROOT / "data" / "processed"

VALIDATION_FEATURE_DIR = (
    PROCESSED / "reranking_validation_features"
)

MODEL_DIR = ROOT / "models" / "reranking"
REPORT_DIR = ROOT / "reports" / "reranking"

TARGETS = (
    "label_all",
    "label_played",
)

MODEL_NAMES = (
    "random_forest",
    "mlp",
    "gaussian_nb",
)

TOP_K = 10

# Process predictions in smaller chunks to control RAM.
PREDICTION_BATCH_SIZE = 20_000


def load_models():
    """Load all six previously trained reranking models."""

    models = {}

    for target in TARGETS:

        models[target] = {}

        for model_name in MODEL_NAMES:

            path = (
                MODEL_DIR
                / target
                / f"{model_name}.joblib"
            )

            if not path.exists():
                raise FileNotFoundError(
                    f"Model not found: {path}"
                )

            print(f"Loading {path.relative_to(ROOT)}")

            models[target][model_name] = joblib.load(path)

    return models


def get_positive_probability(model, X):
    """Return probability of class 1."""

    probabilities = model.predict_proba(X)

    classes = list(model.classes_)

    if 1 not in classes:
        raise ValueError(
            "The loaded model does not contain positive class 1."
        )

    positive_index = classes.index(1)

    return probabilities[:, positive_index]


def predict_in_batches(model, X):
    """Predict positive probabilities without large temporary arrays."""

    predictions = np.empty(
        len(X),
        dtype=np.float32
    )

    for start in range(
        0,
        len(X),
        PREDICTION_BATCH_SIZE
    ):

        end = min(
            start + PREDICTION_BATCH_SIZE,
            len(X)
        )

        predictions[start:end] = get_positive_probability(
            model,
            X[start:end]
        )

    return predictions


def add_top_recommendations(
    recommendations,
    data,
    score_column,
    model_name,
):
    """Keep Top-K candidates for every user in one partition."""

    ranked = data.sort_values(
        ["user_id", score_column, "item_id"],
        ascending=[True, False, True],
        kind="mergesort"
    )

    top = (
        ranked.groupby(
            "user_id",
            observed=True,
            sort=False
        )
        .head(TOP_K)
    )

    for user, group in top.groupby(
        "user_id",
        observed=True,
        sort=False
    ):

        recommendations[model_name][user] = (
            group["item_id"].tolist()
        )


def build_recommendations(models, feature_dir=VALIDATION_FEATURE_DIR):
    """Generate Top-K recommendations for all six models and Hybrid WSF.

    feature_dir - thư mục đặc trưng ứng viên (val ở s39, test ở test_models.py).
    """

    parts = sorted(
        feature_dir.glob("part-*.parquet")
    )

    if not parts:
        raise FileNotFoundError(
            f"No candidate features found in {feature_dir}"
        )

    recommendations = {
        target: {
            "hybrid_wsf": {},
            **{
                model_name: {}
                for model_name in MODEL_NAMES
            }
        }
        for target in TARGETS
    }

    print(f"\nValidation partitions: {len(parts)}")
    print(f"Prediction batch size: {PREDICTION_BATCH_SIZE:,}")

    for part_index, part_path in enumerate(parts):

        data = pd.read_parquet(part_path)

        X = data[FEATURE_COLUMNS].to_numpy(
            dtype=np.float32
        )

        if not np.isfinite(X).all():
            raise ValueError(
                f"Non-finite features in {part_path.name}"
            )

        # Hybrid WSF is the original weighted-score ranking.
        # It is evaluated on the same candidate pool.
        add_top_recommendations(
            recommendations["label_all"],
            data,
            "hybrid_score",
            "hybrid_wsf"
        )

        add_top_recommendations(
            recommendations["label_played"],
            data,
            "hybrid_score",
            "hybrid_wsf"
        )

        # Score candidates separately for each target.
        for target in TARGETS:

            for model_name in MODEL_NAMES:

                model = models[target][model_name]

                score = predict_in_batches(
                    model,
                    X
                )

                data["rerank_score"] = score

                add_top_recommendations(
                    recommendations[target],
                    data,
                    "rerank_score",
                    model_name
                )

                del score

        print(
            f"Processed {part_index + 1}/{len(parts)}: "
            f"{part_path.name}"
        )

        del X
        del data

    return recommendations


def evaluate_recommendations(
    recommendations,
    validation,
    train,
):
    """Evaluate every ranking with the shared project metrics."""

    results = []

    relevant_all = user_sets(validation)

    relevant_played = user_sets(
        validation,
        only_played=True
    )

    seen_train = user_sets(train)

    n_items = train["item_id"].nunique()

    for target in TARGETS:

        relevant = (
            relevant_all
            if target == "label_all"
            else relevant_played
        )

        eval_data = {
            "relevant": relevant,
            "exclude": {
                user: seen_train.get(user, set())
                for user in relevant
            },
            "n_items": n_items,
        }

        print("\n" + "=" * 65)
        print(f"Evaluation target: {target}")
        print(f"Users: {len(relevant):,}")
        print("=" * 65)

        for model_name, user_recs in (
            recommendations[target].items()
        ):

            def recommend_fn(user, exclude, k):
                # Candidates have already excluded Train games.
                return user_recs.get(user, [])[:k]

            metrics = evaluate(
                recommend_fn,
                eval_data,
                k=TOP_K
            )

            row = {
                "target": target,
                "model": model_name,
                **metrics,
            }

            results.append(row)

            print(
                f"\n{model_name}:"
            )

            print(
                f"  Precision@{TOP_K}: "
                f"{metrics['precision']:.6f}"
            )

            print(
                f"  Recall@{TOP_K}: "
                f"{metrics['recall']:.6f}"
            )

            print(
                f"  NDCG@{TOP_K}: "
                f"{metrics['ndcg']:.6f}"
            )

            print(
                f"  Hit Rate: "
                f"{metrics['hit_rate']:.6f}"
            )

            print(
                f"  Coverage: "
                f"{metrics['coverage']:.6f}"
            )

    return pd.DataFrame(results)


def main():

    print("Loading Train and Validation...")

    train = pd.read_parquet(
        PROCESSED / "train.parquet"
    )

    validation = pd.read_parquet(
        PROCESSED / "val.parquet"
    )

    print(f"Train interactions: {len(train):,}")
    print(f"Validation interactions: {len(validation):,}")
    print(f"Train catalog size: {train['item_id'].nunique():,}")

    print("\nLoading trained reranking models...")

    models = load_models()

    print("\nBuilding recommendations...")

    recommendations = build_recommendations(models)

    print("\nEvaluating recommendations...")

    results = evaluate_recommendations(
        recommendations,
        validation,
        train
    )

    REPORT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        REPORT_DIR / "s39_validation_results.csv"
    )

    results.to_csv(
        output_path,
        index=False
    )

    print("\n" + "=" * 65)
    print("FINAL VALIDATION COMPARISON")
    print("=" * 65)

    for target in TARGETS:

        subset = results[
            results["target"] == target
        ].sort_values(
            "ndcg",
            ascending=False
        )

        print(f"\n{target}:")

        print(
            subset[
                [
                    "model",
                    "precision",
                    "recall",
                    "ndcg",
                    "hit_rate",
                    "coverage",
                ]
            ].to_string(index=False)
        )

    print(f"\nSaved results: {output_path}")


if __name__ == "__main__":
    main()
