"""Vẽ hình tinh chỉnh tham số trên val (GĐ7 s41) từ reports/tuning/*.csv.

Hình tạo ra (reports/figures/):
    s41_tuning_knn_kmeans.png - NDCG@10 và Coverage theo K của User-KNN, Item-KNN, K-means
    s41_kmeans_elbow.png      - inertia (elbow) và silhouette theo số cụm
    s41_association_rules.png - NDCG@10 theo (min_support, min_confidence)
    s41_hybrid_weights.png    - NDCG@10 theo bộ trọng số hybrid

Run from project root:
    python -m src.plot_tuning
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # chỉ lưu file PNG, không mở cửa sổ (máy không có Tk vẫn chạy được)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import evaluate, make_eval_data
from src.models.baseline import popularity_ranking, top_k_from_ranking
from src.tuning import TUNING_DIR, load_splits


ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "reports" / "figures"

SERIES = "#257de0"      # màu mô hình
REFERENCE = "#8c8c8c"   # màu đường mốc Most Popular
TEXT = "#191919"
MUTED = "#666666"


def most_popular_val_ndcg():
    """NDCG@10 trên val của Most Popular (fit trên train): đường mốc cho mọi hình."""
    train, val, test, _ = load_splits()
    val_data = make_eval_data(train, val, test, which="val", only_played=False)
    ranking = popularity_ranking(train)
    result = evaluate(
        lambda user, exclude, k: top_k_from_ranking(ranking, exclude, k), val_data, k=10
    )
    return result["ndcg"], result["coverage"]


def style(ax):
    """Lưới và trục nhạt để dữ liệu nổi lên."""
    ax.grid(alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#bbbbbb")
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_curve(ax, df, param, metric, reference=None, log_x=True):
    """Một đường theo tham số, đánh dấu cấu hình được chọn (NDCG val cao nhất)."""
    best = df.loc[df["ndcg"].idxmax()]
    ax.plot(df[param], df[metric], color=SERIES, linewidth=2, marker="o", markersize=5)
    ax.plot(best[param], best[metric], marker="o", markersize=10,
            markerfacecolor="none", markeredgecolor=TEXT, markeredgewidth=1.5)
    ax.annotate(f"chọn {param.split('_')[-1]} = {best[param]:g}",
                (best[param], best[metric]), textcoords="offset points",
                xytext=(6, -14), fontsize=8, color=TEXT)
    if reference is not None:
        ax.axhline(reference, color=REFERENCE, linestyle="--", linewidth=1.2)
        ax.annotate("Most Popular", (df[param].min(), reference), textcoords="offset points",
                    xytext=(0, 4), fontsize=8, color=MUTED)
    if log_x:
        ax.set_xscale("log")
        ax.set_xticks(df[param])
        ax.set_xticklabels([f"{v:g}" for v in df[param]])
        ax.minorticks_off()
    style(ax)


def plot_knn_kmeans(pop_ndcg, pop_coverage):
    panels = [
        ("user_knn", "n_neighbors", "User-KNN: số láng giềng K"),
        ("item_knn", "n_neighbors", "Item-KNN: số láng giềng K"),
        ("kmeans", "n_clusters", "K-means: số cụm K"),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex="col")

    for col, (name, param, title) in enumerate(panels):
        df = pd.read_csv(TUNING_DIR / f"{name}_val.csv")
        plot_curve(axes[0, col], df, param, "ndcg", pop_ndcg)
        plot_curve(axes[1, col], df, param, "coverage", pop_coverage)
        axes[0, col].set_title(title, fontsize=10, color=TEXT)
        axes[1, col].set_xlabel(param.replace("_", " "), fontsize=9, color=MUTED)

    axes[0, 0].set_ylabel("NDCG@10 (val)", fontsize=9, color=MUTED)
    axes[1, 0].set_ylabel("Coverage (val)", fontsize=9, color=MUTED)
    fig.suptitle("Tinh chỉnh trên tập validation (fit trên train)", fontsize=11, color=TEXT)
    fig.tight_layout()
    path = FIGURES / "s41_tuning_knn_kmeans.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_kmeans_elbow():
    df = pd.read_csv(TUNING_DIR / "kmeans_val.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))

    for ax, metric, label in [
        (axes[0], "inertia", "Inertia (tổng bình phương khoảng cách tới tâm)"),
        (axes[1], "silhouette", "Silhouette (mẫu 10.000 user)"),
    ]:
        data = df.dropna(subset=[metric])
        ax.plot(data["n_clusters"], data[metric], color=SERIES, linewidth=2, marker="o", markersize=5)
        ax.set_xscale("log")
        ax.set_xticks(data["n_clusters"])
        ax.set_xticklabels([f"{v:g}" for v in data["n_clusters"]])
        ax.minorticks_off()
        ax.set_title(label, fontsize=10, color=TEXT)
        ax.set_xlabel("số cụm K", fontsize=9, color=MUTED)
        style(ax)

    fig.tight_layout()
    path = FIGURES / "s41_kmeans_elbow.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def heatmap(ax, table, xlabel, ylabel, title):
    """Heatmap một màu (sequential), ghi giá trị trong ô, viền ô tốt nhất."""
    values = table.to_numpy()
    image = ax.imshow(values, cmap="Blues", aspect="auto", origin="lower")
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels([f"{c:g}" for c in table.columns], fontsize=8)
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels([f"{r:g}" for r in table.index], fontsize=8)
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.set_title(title, fontsize=10, color=TEXT)

    finite = np.where(np.isfinite(values), values, -np.inf)
    best = np.unravel_index(np.argmax(finite), values.shape)
    threshold = np.nanmin(values) + 0.6 * (np.nanmax(values) - np.nanmin(values))
    for (r, c), v in np.ndenumerate(values):
        if np.isfinite(v):
            ax.text(c, r, f"{v:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if v > threshold else TEXT)
    ax.add_patch(plt.Rectangle((best[1] - 0.5, best[0] - 0.5), 1, 1,
                               fill=False, edgecolor=TEXT, linewidth=2))
    return image


def plot_association_rules():
    df = pd.read_csv(TUNING_DIR / "association_rules_val.csv")
    table = df.pivot(index="min_support", columns="min_confidence", values="ndcg")
    fig, ax = plt.subplots(figsize=(5.5, 4))
    image = heatmap(ax, table, "min_confidence", "min_support", "Luật kết hợp: NDCG@10 (val)")
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    path = FIGURES / "s41_association_rules.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_hybrid():
    df = pd.read_csv(TUNING_DIR / "hybrid_score_val.csv")
    table = df.pivot(index="w_item_knn", columns="w_user_knn", values="ndcg")
    fig, ax = plt.subplots(figsize=(7.5, 6))
    image = heatmap(
        ax, table, "trọng số User-KNN", "trọng số Item-KNN",
        "Hybrid: NDCG@10 (val); trọng số Content-Based = 1 − hai trọng số còn lại",
    )
    fig.colorbar(image, ax=ax, shrink=0.8)
    fig.tight_layout()
    path = FIGURES / "s41_hybrid_weights.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def main():
    FIGURES.mkdir(parents=True, exist_ok=True)
    pop_ndcg, pop_coverage = most_popular_val_ndcg()
    print(f"Most Popular trên val: NDCG {pop_ndcg:.4f}, coverage {pop_coverage:.4f}")

    paths = [
        plot_knn_kmeans(pop_ndcg, pop_coverage),
        plot_kmeans_elbow(),
        plot_association_rules(),
    ]
    if (TUNING_DIR / "hybrid_score_val.csv").exists():
        paths.append(plot_hybrid())

    for path in paths:
        print("Saved:", path.relative_to(ROOT))


if __name__ == "__main__":
    main()
