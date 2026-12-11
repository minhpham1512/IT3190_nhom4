
"""Plot final recommender evaluation results.

Run from project root:
    python -m src.plot_results
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # chỉ lưu file PNG, không mở cửa sổ (máy không có Tk vẫn chạy được)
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

COMPARISON = REPORTS / "final_comparison.csv"

# Baseline tô xám để người đọc thấy ngay mốc so sánh; mô hình của nhóm tô xanh.
BASELINES = {"Random", "Most Popular", "Most Played"}
MODEL_COLOR = "#257de0"
BASELINE_COLOR = "#a6a6a6"
TEXT = "#191919"
MUTED = "#666666"

# Tiền tố tên hình → giá trị cột "answer" trong final_comparison.csv.
ANSWERS = {
    "all": "all games",
    "played": "played games only",
}


def bar_colors(models):
    return [BASELINE_COLOR if m in BASELINES else MODEL_COLOR for m in models]


def plot_metric(df, metric, title, output):
    df = df.sort_values(metric, ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))

    bars = ax.barh(df["model"], df[metric], color=bar_colors(df["model"]), height=0.7)

    ax.set_title(title, color=TEXT)
    ax.set_xlabel("Score", color=MUTED)
    ax.grid(axis="x", alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    # Chừa 15% bên phải cho nhãn số, không để nhãn tràn khung.
    ax.set_xlim(0, df[metric].max() * 1.15)

    for bar, value in zip(bars, df[metric]):
        ax.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" {value:.4f}",
            va="center",
            fontsize=8,
            color=TEXT,
        )

    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=MODEL_COLOR),
            plt.Rectangle((0, 0), 1, 1, color=BASELINE_COLOR),
        ],
        labels=["mô hình của nhóm", "baseline"],
        loc="lower right",
        frameon=False,
        fontsize=8,
    )

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_ndcg_vs_coverage(df, output):
    """Đánh đổi chính xác ↔ đa dạng: mỗi mô hình một điểm (s43)."""
    df = df[df["model"] != "Random"]   # coverage 100%, NDCG ~0: kéo giãn trục vô ích

    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.scatter(df["coverage"], df["ndcg"], s=70, c=bar_colors(df["model"]),
               edgecolors="white", linewidths=2, zorder=3)

    for _, row in df.iterrows():
        ax.annotate(row["model"], (row["coverage"], row["ndcg"]),
                    textcoords="offset points", xytext=(7, 4), fontsize=8, color=TEXT)

    ax.set_xscale("log")
    ax.set_xlabel("Catalog coverage (thang log)", color=MUTED)
    ax.set_ylabel("NDCG@10", color=MUTED)
    ax.set_title("Đánh đổi độ chính xác và độ phủ (test, tất cả game)", color=TEXT)
    ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    ax.set_xlim(df["coverage"].min() / 1.5, df["coverage"].max() * 3)

    fig.tight_layout()
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)

    if not COMPARISON.exists():
        raise FileNotFoundError(f"{COMPARISON} (chạy python -m src.compare_results trước)")

    comparison = pd.read_csv(COMPARISON)

    required = ["model", "answer"] + list(METRICS)
    missing = [
        column for column in required
        if column not in comparison.columns
    ]

    if missing:
        raise ValueError(
            f"{COMPARISON.name} is missing columns: {missing}"
        )

    for answer, answer_value in ANSWERS.items():
        df = comparison[comparison["answer"] == answer_value]

        if df.empty:
            raise ValueError(f"{COMPARISON.name} has no rows for {answer_value!r}")

        for metric, label in METRICS.items():
            plot_metric(
                df,
                metric,
                f"{label} - {answer}",
                FIGURES / f"{answer}_{metric}.png",
            )

    plot_ndcg_vs_coverage(
        comparison[comparison["answer"] == "all games"],
        FIGURES / "s43_ndcg_vs_coverage.png",
    )

    print("All charts saved to:", FIGURES)


if __name__ == "__main__":
    main()
