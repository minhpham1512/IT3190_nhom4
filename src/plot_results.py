
"""Plot final recommender evaluation results.

Run from project root:
    python -m src.plot_results
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

METRICS = {
    "precision": "Precision@10",
    "recall": "Recall@10",
    "ndcg": "NDCG@10",
    "hit_rate": "Hit Rate@10",
    "coverage": "Catalog Coverage",
}

ANSWER_FILES = {
    "all": "final_comparison_all.csv",
    "played": "final_comparison_played.csv",
}


def plot_metric(df, metric, title, output):
    df = df.sort_values(metric, ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(df["model"], df[metric])

    ax.set_title(title)
    ax.set_xlabel("Score")
    ax.set_ylabel("Model")
    ax.grid(axis="x", alpha=0.3)

    for bar, value in zip(bars, df[metric]):
        ax.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {value:.4f}",
            va="center",
            fontsize=8,
        )

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    for answer, filename in ANSWER_FILES.items():
        path = REPORTS / filename

        if not path.exists():
            raise FileNotFoundError(path)

        df = pd.read_csv(path)

        required = ["model"] + list(METRICS)
        missing = [
            column for column in required
            if column not in df.columns
        ]

        if missing:
            raise ValueError(
                f"{filename} is missing columns: {missing}"
            )

        for metric, label in METRICS.items():
            plot_metric(
                df,
                metric,
                f"{label} - {answer}",
                FIGURES / f"{answer}_{metric}.png",
            )

    print("All charts saved to:", FIGURES)


if __name__ == "__main__":
    main()
