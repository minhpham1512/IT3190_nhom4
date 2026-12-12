"""GĐ7: phân tích kết quả trên test từ top-10 đã lưu của từng mô hình (data/processed/test_recs/).

Không fit lại mô hình nào: mọi phân tích đọc top-10 mà bước chấm test của từng mô hình đã lưu
(src.tuning.save_recs), nên số tổng khớp đúng bảng reports/final_comparison.csv.

Chạy (từ thư mục gốc repo, sau khi đã chạy xong GĐ5–GĐ6):
    python -m src.analysis              # chạy tất cả
    python -m src.analysis groups       # s42: theo nhóm user (số game đã biết)
    python -m src.analysis popularity   # s43: thiên lệch phổ biến
    python -m src.analysis examples     # s44: ví dụ định tính
    python -m src.analysis importance   # độ quan trọng đặc trưng của reranker Random Forest
"""
import sys
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # chỉ lưu file PNG, không mở cửa sổ (máy không có Tk vẫn chạy được)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.evaluate import make_eval_data
from src.metrics import hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k
from src.tuning import load_recs, load_splits

ROOT = Path(__file__).resolve().parents[1]
PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
K = 10

# Tên file test_recs → tên hiển thị. Reranker có hai mô hình (một cho mỗi nhãn) nên
# cách chấm "all games" dùng reranker_all, "played games only" dùng reranker_played.
ALL_MODELS = {
    "random": "Random",
    "most_popular": "Most Popular",
    "most_played": "Most Played",
    "content_based": "Content-based",
    "kmeans": "K-means",
    "association_rules": "Luật kết hợp",
    "item_knn": "Item-KNN",
    "user_knn": "User-KNN",
    "hybrid": "Hybrid",
    "reranker": "Reranker",
}
# Tên mô hình trong reports/final_comparison.csv (để đối chiếu số tổng).
FINAL_NAMES = {
    "random": "Random", "most_popular": "Most Popular", "most_played": "Most Played",
    "content_based": "Content-Based", "kmeans": "K-means", "association_rules": "Association Rules",
    "item_knn": "Item-KNN", "user_knn": "User-KNN", "hybrid": "Hybrid Weighted Score Fusion",
    "reranker": "Reranker",
}
GROUP_MODELS = ["most_popular", "user_knn", "item_knn", "hybrid", "reranker"]
ANSWERS = {"all games": False, "played games only": True}

# Nhóm theo số game user có trong train + val = lịch sử mô hình cuối được biết khi gợi ý.
# k-core ≥ 5 game và 80% vào train + val → user ít nhất có 4 game đã biết.
GROUP_BINS = [0, 10, 50, 200, np.inf]
GROUP_LABELS = ["≤ 10", "11–50", "51–200", "> 200"]

# Màu: Most Popular là mốc (xám như plot_results.py), 4 mô hình theo thứ tự cố định
# của bảng màu categorical (đã chạy bộ kiểm tra màu: đạt CVD, cần nhãn số → có nhãn + CSV).
MODEL_COLORS = {
    "most_popular": "#a6a6a6",
    "user_knn": "#257de0",
    "item_knn": "#f47230",
    "hybrid": "#00b894",
    "reranker": "#f2a600",
}
TEXT, MUTED = "#191919", "#666666"


def recs_file(model, answer):
    if model == "reranker":
        return "reranker_all" if answer == "all games" else "reranker_played"
    return model


def library_size(train, val):
    """Số game mỗi user trong train + val."""
    known = pd.concat([train[["user_id"]], val[["user_id"]]])
    sizes = known["user_id"].astype(str).value_counts()
    return sizes


def user_group(sizes):
    return pd.cut(sizes, GROUP_BINS, labels=GROUP_LABELS)


def per_user_scores(recs, relevant):
    """Điểm từng user (giống evaluate(), nhưng giữ riêng từng user để chia nhóm)."""
    rows = []
    for user, rel in relevant.items():
        rec = recs.get(str(user), [])
        rel = {str(i) for i in rel}
        rows.append((str(user), precision_at_k(rec, rel, K), recall_at_k(rec, rel, K),
                     ndcg_at_k(rec, rel, K), hit_rate_at_k(rec, rel, K)))
    return pd.DataFrame(rows, columns=["user_id", "precision", "recall", "ndcg", "hit_rate"])


# ------------------------------------------------------------------ s42
def by_user_group(train, val, test):
    groups = user_group(library_size(train, val))
    final = pd.read_csv(REPORTS / "final_comparison.csv")
    rows = []

    for answer, only_played in ANSWERS.items():
        relevant = make_eval_data(train, val, test, which="test", only_played=only_played)["relevant"]
        for model in GROUP_MODELS:
            scores = per_user_scores(load_recs(recs_file(model, answer)), relevant)
            scores["group"] = scores["user_id"].map(groups)

            # Kiểm tra: trung bình mọi user phải khớp bảng cuối (cùng top-10, cùng bộ chấm).
            name = ALL_MODELS[model]
            expected = final[(final["answer"] == answer) & (final["model"] == FINAL_NAMES[model])]
            overall = scores["ndcg"].mean()
            if not np.isclose(overall, expected["ndcg"].iloc[0], atol=1e-9):
                raise AssertionError(f"{name} {answer}: NDCG {overall} ≠ bảng cuối {expected['ndcg'].iloc[0]}")

            for group, part in scores.groupby("group", observed=True):
                rows.append({"model": name, "answer": answer, "group": group,
                             "n_users": len(part), **part[["precision", "recall", "ndcg", "hit_rate"]].mean()})
            rows.append({"model": name, "answer": answer, "group": "tất cả",
                         "n_users": len(scores), **scores[["precision", "recall", "ndcg", "hit_rate"]].mean()})

    df = pd.DataFrame(rows)
    out = REPORTS / "s42_by_user_group.csv"
    df.to_csv(out, index=False)
    print(f"Đã lưu {out.relative_to(ROOT)}")
    view = df[df["answer"] == "all games"].pivot(index="group", columns="model", values="ndcg")
    print("\nNDCG@10 theo nhóm (all games):")
    print(view.reindex(GROUP_LABELS + ["tất cả"])[[ALL_MODELS[m] for m in GROUP_MODELS]].round(3).to_string())
    print("\nSố user mỗi nhóm:", df[(df["answer"] == "all games") & (df["model"] == "User-KNN")]
          .set_index("group")["n_users"].to_dict())
    plot_groups(df[df["answer"] == "all games"])


def plot_groups(df):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharey=False)
    x = np.arange(len(GROUP_LABELS))
    width = 0.16
    n_users = df[df["model"] == "User-KNN"].set_index("group")["n_users"]

    for ax, metric, title in [(axes[0], "ndcg", "NDCG@10"), (axes[1], "hit_rate", "Hit rate@10")]:
        for i, model in enumerate(GROUP_MODELS):
            part = df[df["model"] == ALL_MODELS[model]].set_index("group").reindex(GROUP_LABELS)
            pos = x + (i - 2) * width
            bars = ax.bar(pos, part[metric], width, color=MODEL_COLORS[model],
                          edgecolor="white", linewidth=1, label=ALL_MODELS[model])
            for bar, value in zip(bars, part[metric]):
                ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:.2f}",
                        ha="center", va="bottom", fontsize=7, color=TEXT)
        ax.set_xticks(x, [f"{g}\n({n_users[g]:,} user)" for g in GROUP_LABELS], color=TEXT)
        ax.set_xlabel("Số game đã biết của user (train + val)", color=MUTED)
        ax.set_title(f"{title} theo nhóm user (test, tất cả game)", color=TEXT)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=9)
    fig.tight_layout()
    out = FIGURES / "s42_by_user_group.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Đã lưu {out.relative_to(ROOT)}")


# ------------------------------------------------------------------ s43
def item_stats(train_val):
    """Số người sở hữu, tỉ lệ đã mở (train + val) và cờ miễn phí của mỗi game."""
    data = train_val.assign(item_id=train_val["item_id"].astype(str))
    stats = data.groupby("item_id").agg(owners=("user_id", "size"), play_rate=("played", "mean"))
    games = pd.read_parquet(PROCESSED / "games_clean.parquet", columns=["id", "is_free"])
    free = games.drop_duplicates("id").set_index("id")["is_free"]
    stats["is_free"] = free.reindex(stats.index).fillna(False).astype(bool)
    stats["pop_rank"] = stats["owners"].rank(ascending=False, method="first")
    return stats


def popularity_profile(users, items, stats):
    """Chỉ số thiên lệch phổ biến trên danh sách cặp (user, game), mỗi cặp = 1 ô top-10 hoặc 1 đáp án.

    Mỗi user MỘT phiếu: tính tỉ lệ trong từng user rồi lấy trung bình các user. Nếu gộp mọi
    dòng thì user nhiều game (nhiều dòng đáp án test) lấn át, trong khi mô hình gợi ý cho mỗi
    user đúng 10 ô → mốc "đáp án test" và các mô hình không cùng thước đo.
    Game không có trong train + val (không có độ phổ biến) bị bỏ ra, đếm ở cột n_unknown.

    Input:  users, items - mảng cùng độ dài (chuỗi)
            stats        - kết quả item_stats
    Output: dict chỉ số; median_owners tính trên mọi ô (không theo user)
    """
    s = stats.reindex(items)
    known = s["owners"].notna().to_numpy()
    s, users = s[known], np.asarray(users)[known]
    n_top1 = int(np.ceil(0.01 * len(stats)))
    n_top10 = int(np.ceil(0.10 * len(stats)))
    flags = pd.DataFrame({
        "pct_top1": (s["pop_rank"] <= n_top1).to_numpy(),
        "pct_top10": (s["pop_rank"] <= n_top10).to_numpy(),
        "mean_owners": s["owners"].to_numpy(),
        "pct_free": s["is_free"].astype(bool).to_numpy(),
        "mean_item_play_rate": s["play_rate"].to_numpy(),
    }).groupby(users).mean()
    return {
        "n_users": len(flags),
        "n_slots": len(s),
        "n_unknown": int((~known).sum()),
        **flags.mean().to_dict(),
        "median_owners": s["owners"].median(),
    }


def flatten_recs(recs):
    """{user: [game, …]} → hai mảng users, items cùng độ dài."""
    users = np.concatenate([np.full(len(v), str(u), dtype=object) for u, v in recs.items()])
    items = np.concatenate([np.asarray(v, dtype=object) for v in recs.values()])
    return users, items


def popularity_bias(train, val, test):
    train_val = pd.concat([train, val], ignore_index=True)
    stats = item_stats(train_val)
    final = pd.read_csv(REPORTS / "final_comparison.csv")
    final = final[final["answer"] == "all games"]
    rows = []

    # Mốc so sánh: game user thật sự có trong test, cũng tính mỗi user một phiếu như mô hình.
    # Mô hình "lệch về phổ biến" khi tỉ lệ top 1% trong gợi ý cao hơn hẳn tỉ lệ đó trong đáp án.
    test_users = test["user_id"].astype(str).to_numpy()
    test_items = test["item_id"].astype(str).to_numpy()
    played = test["played"].to_numpy(dtype=bool)
    rows.append({"model": "Đáp án test (tất cả game)", **popularity_profile(test_users, test_items, stats)})
    rows.append({"model": "Đáp án test (đã mở)",
                 **popularity_profile(test_users[played], test_items[played], stats)})

    for model, name in ALL_MODELS.items():
        files = ["reranker_all", "reranker_played"] if model == "reranker" else [model]
        for file in files:
            users, items = flatten_recs(load_recs(file))
            label = name if file != "reranker_played" else "Reranker (nhãn đã mở)"
            row = {"model": label, **popularity_profile(users, items, stats)}
            match = final[final["model"] == FINAL_NAMES[model]]
            if file != "reranker_played":
                row["ndcg"] = match["ndcg"].iloc[0]
                row["coverage"] = match["coverage"].iloc[0]
            rows.append(row)

    df = pd.DataFrame(rows)
    out = REPORTS / "s43_popularity_bias.csv"
    df.to_csv(out, index=False)
    print(f"Đã lưu {out.relative_to(ROOT)} (top 1% = {int(np.ceil(0.01 * len(stats)))} game)")
    print(df.round(3).to_string(index=False))
    plot_popularity(df)


def plot_popularity(df):
    reference = df[df["model"] == "Đáp án test (tất cả game)"]["pct_top1"].iloc[0]
    models = df[~df["model"].str.startswith("Đáp án")].sort_values("pct_top1")
    baseline = {"Random", "Most Popular", "Most Played"}
    colors = ["#a6a6a6" if m in baseline else "#257de0" for m in models["model"]]

    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.barh(models["model"], models["pct_top1"] * 100, color=colors, height=0.7)
    for bar, value in zip(bars, models["pct_top1"] * 100):
        ax.text(value + 1, bar.get_y() + bar.get_height() / 2, f"{value:.1f}%",
                va="center", fontsize=9, color=TEXT)
    ax.axvline(reference * 100, color=TEXT, linestyle="--", linewidth=1)
    ax.text(reference * 100 + 1, -0.9, f"đáp án test: {reference * 100:.1f}%",
            fontsize=9, color=TEXT, va="bottom")
    ax.set_xlim(0, 115)
    ax.set_xlabel("% gợi ý top-10 thuộc top 1% game phổ biến nhất (trung bình theo user)", color=MUTED)
    ax.set_title("Thiên lệch phổ biến của từng mô hình (test)", color=TEXT)
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    out = FIGURES / "s43_popularity_bias.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Đã lưu {out.relative_to(ROOT)}")


# ------------------------------------------------------------------ s44
EXAMPLE_MODELS = ["most_popular", "user_knn", "reranker"]
EXAMPLE_GROUPS = {"≤ 10": "ít game", "11–50": "số game trung bình", "51–200": "nhiều game"}


def pick_examples(train, val, test, seed=42):
    """Một user ngẫu nhiên (seed 42) mỗi nhóm, trong số user có ≥ 2 game đã mở ở test.

    Chọn ngẫu nhiên chứ không chọn user mô hình đoán trúng, để ví dụ không bị "chọn đẹp".
    """
    groups = user_group(library_size(train, val))
    played_test = test[test["played"]]["user_id"].astype(str).value_counts()
    rng = np.random.default_rng(seed)
    chosen = {}
    for group in EXAMPLE_GROUPS:
        pool = sorted(set(groups[groups == group].index) & set(played_test[played_test >= 2].index))
        chosen[group] = pool[rng.integers(len(pool))]
    return chosen


def qualitative_examples(train, val, test):
    items = pd.read_parquet(INTERIM / "items.parquet")
    name_of = dict(zip(items["item_id"].astype(str), items["item_name"]))
    recs = {m: load_recs(recs_file(m, "all games")) for m in EXAMPLE_MODELS}
    history = pd.concat([train, val], ignore_index=True)
    history["user_id"] = history["user_id"].astype(str)
    history["item_id"] = history["item_id"].astype(str)
    answers = test.assign(user_id=test["user_id"].astype(str), item_id=test["item_id"].astype(str))

    lines = ["# s44 – Ví dụ định tính (test, top-10)", "",
             "Chọn ngẫu nhiên (seed 42) một user mỗi nhóm trong số user có ≥ 2 game đã mở ở test; "
             "không chọn theo việc mô hình đoán trúng.",
             "✓ = game có trong test của user (đáp án, chấm \"tất cả game\"); "
             "▶ = đáp án và user đã mở game đó.", ""]

    for group, user in pick_examples(train, val, test).items():
        lib = history[history["user_id"] == user].sort_values("playtime_forever", ascending=False)
        ans = answers[answers["user_id"] == user]
        played = set(ans.loc[ans["played"], "item_id"])
        relevant = set(ans["item_id"])

        lines += [f"## User {EXAMPLE_GROUPS[group]} ({group} game đã biết): `{user}`", "",
                  f"**Thư viện đã biết** ({len(lib)} game, xếp theo giờ chơi, hiện tối đa 15):", ""]
        for row in lib.head(15).itertuples():
            # Đổi dấu thập phân trên riêng chuỗi số giờ: tên game có thể chứa dấu chấm (F.E.A.R.).
            hours = (f"{row.playtime_forever / 60:.1f}".replace(".", ",") + " giờ"
                     if row.playtime_forever else "chưa chơi")
            lines.append(f"- {name_of.get(row.item_id, row.item_id)} – {hours}")
        if len(lib) > 15:
            lines.append(f"- … và {len(lib) - 15} game khác")
        lines += ["", f"**Đáp án test** ({len(relevant)} game, {len(played)} đã mở): "
                  + ", ".join(sorted(name_of.get(i, i) for i in relevant)), ""]

        header = "| Hạng | " + " | ".join(ALL_MODELS[m] for m in EXAMPLE_MODELS) + " |"
        lines += [header, "|---|" + "---|" * len(EXAMPLE_MODELS)]
        hits = {m: 0 for m in EXAMPLE_MODELS}
        for rank in range(K):
            cells = []
            for m in EXAMPLE_MODELS:
                top = recs[m].get(user, [])
                if rank >= len(top):
                    cells.append("")
                    continue
                item = top[rank]
                mark = " ▶" if item in played else (" ✓" if item in relevant else "")
                hits[m] += item in relevant
                cells.append(f"{name_of.get(item, item)}{mark}")
            lines.append(f"| {rank + 1} | " + " | ".join(cells) + " |")
        lines += ["| **Trúng** | " + " | ".join(f"**{hits[m]}/10**" for m in EXAMPLE_MODELS) + " |", ""]

    out = REPORTS / "s44_examples.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))
    print(f"Đã lưu {out.relative_to(ROOT)}")


# ------------------------------------------------------------------ reranker
def feature_importance(n_rows=300_000, seed=42):
    """Độ quan trọng đặc trưng của reranker Random Forest cho hai nhãn.

    - MDI (feature_importances_): có sẵn, nhưng thiên về đặc trưng liên tục nhiều giá trị.
    - Hoán vị (permutation): AUC giảm bao nhiêu khi xáo một đặc trưng, đo trên mẫu ứng viên
      VAL (không phải dữ liệu học của reranker) → đáng tin hơn, dùng làm hình chính.
    """
    from sklearn.inspection import permutation_importance

    from src.models.reranking.features import FEATURE_COLUMNS

    parts = sorted((PROCESSED / "reranking_validation_features").glob("part-*.parquet"))
    if not parts:
        raise FileNotFoundError("Chưa có đặc trưng val: chạy python -m src.models.reranking.build_validation_dataset")
    data = pd.concat([pd.read_parquet(p, columns=FEATURE_COLUMNS + ["label_all", "label_played"])
                      for p in parts], ignore_index=True)
    sample = data.sample(n=min(n_rows, len(data)), random_state=seed)
    del data
    X = sample[FEATURE_COLUMNS].to_numpy(dtype=np.float32)

    rows = []
    for target in ("label_all", "label_played"):
        model = joblib.load(ROOT / "models" / "reranking" / target / "random_forest.joblib")
        y = sample[target].to_numpy()
        perm = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=3,
                                      random_state=seed, n_jobs=1)
        for i, feature in enumerate(FEATURE_COLUMNS):
            rows.append({"target": target, "feature": feature,
                         "mdi": model.feature_importances_[i],
                         "perm_auc_drop": perm.importances_mean[i],
                         "perm_std": perm.importances_std[i]})
        print(f"{target}: xong ({y.mean():.2%} dương trong mẫu {len(y):,} ứng viên val)")

    df = pd.DataFrame(rows)
    out_dir = REPORTS / "reranking"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "feature_importance.csv"
    df.to_csv(out, index=False)
    print(f"Đã lưu {out.relative_to(ROOT)}")
    print(df.pivot(index="feature", columns="target", values="perm_auc_drop")
          .sort_values("label_all", ascending=False).round(4).to_string())
    plot_importance(df)


def plot_importance(df):
    order = (df[df["target"] == "label_all"].sort_values("perm_auc_drop")["feature"].tolist())
    fig, axes = plt.subplots(1, 2, figsize=(13, 7.5), sharey=True)
    xmax = (df["perm_auc_drop"] + df["perm_std"]).max() * 1.2
    titles = {"label_all": "Nhãn: mọi game ở đáp án", "label_played": "Nhãn: chỉ game đã mở"}
    context = {"item_log_owners", "item_play_rate", "item_log_median_hours", "item_log_price",
               "item_is_free", "item_release_year", "user_log_n_games", "user_log_total_hours",
               "user_play_rate"}
    for ax, target in zip(axes, ("label_all", "label_played")):
        part = df[df["target"] == target].set_index("feature").reindex(order)
        colors = ["#f47230" if f in context else "#257de0" for f in order]
        ax.barh(order, part["perm_auc_drop"], xerr=part["perm_std"], color=colors, height=0.7,
                error_kw={"ecolor": MUTED, "elinewidth": 1})
        for y, value in enumerate(part["perm_auc_drop"]):
            ax.text(max(value, 0) + xmax * 0.01, y, f"{value:.3f}", va="center", fontsize=8, color=TEXT)
        ax.set_xlim(min(0, part["perm_auc_drop"].min() * 1.2), xmax)
        ax.set_title(titles[target], color=TEXT)
        ax.set_xlabel("AUC giảm khi xáo đặc trưng (mẫu ứng viên val)", color=MUTED)
        ax.grid(axis="x", alpha=0.3)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    from matplotlib.patches import Patch
    axes[1].legend(handles=[Patch(color="#257de0", label="điểm/thứ hạng mô hình gốc"),
                            Patch(color="#f47230", label="ngữ cảnh game/user")],
                   frameon=False, loc="lower right")
    fig.suptitle("Độ quan trọng đặc trưng của reranker Random Forest (hoán vị)", color=TEXT)
    fig.tight_layout()
    out = FIGURES / "s44_reranker_feature_importance.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"Đã lưu {out.relative_to(ROOT)}")


def main(target="all"):
    FIGURES.mkdir(parents=True, exist_ok=True)
    if target in ("groups", "popularity", "examples", "all"):
        train, val, test, _ = load_splits()
    if target in ("groups", "all"):
        by_user_group(train, val, test)
    if target in ("popularity", "all"):
        popularity_bias(train, val, test)
    if target in ("examples", "all"):
        qualitative_examples(train, val, test)
    if target in ("importance", "all"):
        feature_importance()


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all")
