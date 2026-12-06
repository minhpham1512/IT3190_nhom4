"""Làm sạch dữ liệu interim → processed (GĐ3)."""
import html

import numpy as np
from numpy import float32
import pandas as pd
import scipy.sparse as sp
from sklearn.preprocessing import MultiLabelBinarizer

from src.io import INTERIM_DIR, ROOT
from src.split import split_all

PROCESSED_DIR = ROOT / "data" / "processed"

# Chuỗi chứa "free" nhưng KHÔNG phải giá của một game đầy đủ → để NaN:
# demo / bản dùng thử (Free Demo, Play the Demo, Free to Try) là bản rút gọn,
# phim (Free Movie) không phải game.
NOT_A_GAME_PRICE = r"demo|try|movie"


def clean_price(price_raw: pd.Series) -> pd.DataFrame:
    """Chuyển cột price trộn số/chữ thành số thực + cờ.

    Input:  price_raw - Series chuỗi, ví dụ "4.99", "Free to Play", "Free Demo",
                        "Starting at $499.00", <NA>
    Output: DataFrame cùng index, 3 cột:
            price         float64, đơn vị $, miễn phí = 0.0, không xác định = NaN
            is_free       bool, True khi price == 0
            price_missing bool, True khi price là NaN
    """
    # 1. Chỉ ô gồm toàn con số mới là giá; mọi chuỗi chữ (kể cả "Starting at $499.00") → NaN
    price = pd.to_numeric(price_raw, errors="coerce").astype("float64")
    # 2. Chuỗi "miễn phí" (không phân biệt hoa thường), trừ demo / dùng thử / phim
    is_free_text = price_raw.str.contains("free", case=False, na=False)
    not_game = price_raw.str.contains(NOT_A_GAME_PRICE, case=False, na=False)
    # 3. Gán 0 cho game miễn phí
    price[is_free_text & ~not_game] = 0.0
    # 4-5. Cờ kiểu bool thường; float64 nên NaN == 0 ra False, không ra <NA>
    return pd.DataFrame(
        {
            "price": price,
            "is_free": price.eq(0),
            "price_missing": price.isna(),
        },
        index=price_raw.index,
    )


CRAWL_YEAR = 2016  # review thiếu năm = năm thu thập (review muộn nhất: September 18)
POSTED_FORMAT = "Posted %B %d, %Y."  # %B tên tháng đầy đủ, %d ngày, %Y năm 4 chữ số


def clean_posted(posted_raw: pd.Series) -> pd.DataFrame:
    """Chuyển chuỗi ngày đăng review thành datetime.

    Input:  posted_raw - Series chuỗi dạng "Posted November 5, 2011."
                         hoặc "Posted February 3." (thiếu năm = năm CRAWL_YEAR)
    Output: DataFrame cùng index, 2 cột:
            posted_date   datetime64, NaT nếu không parse được
            year_imputed  bool, True khi năm được điền bằng CRAWL_YEAR
    """
    # 1. Nhận dạng ô thiếu năm bằng regex: "Posted <Tháng> <ngày>." và hết chuỗi
    year_imputed = posted_raw.str.match(r"^Posted \w+ \d{1,2}\.$", na=False)
    # 2. Chèn năm vào TRƯỚC khi parse: "Posted February 29." → "Posted February 29, 2016."
    #    (parse ngày-tháng trước thì pandas dùng năm mặc định 1900, không nhuận → 29/2 lỗi)
    filled = posted_raw.where(
        ~year_imputed,
        posted_raw.str.replace(r"\.$", f", {CRAWL_YEAR}.", regex=True),
    )
    # 3. Mọi ô giờ cùng một định dạng → parse một lần; ô lạ thành NaT
    posted_date = pd.to_datetime(filled, format=POSTED_FORMAT, errors="coerce")
    return pd.DataFrame(
        {"posted_date": posted_date, "year_imputed": year_imputed},
        index=posted_raw.index,
    )


# "1,234 of 3,089 people (40%) found this review helpful": số có thể chứa dấu phẩy hàng nghìn
HELPFUL_PATTERN = r"^([\d,]+) of ([\d,]+) people"
NO_RATINGS = "No ratings yet"


def clean_helpful(helpful_raw: pd.Series) -> pd.DataFrame:
    """Tách chuỗi helpful thành số phiếu và tỉ lệ đã làm trơn Laplace.

    Input:  helpful_raw - Series chuỗi dạng
                          "2 of 3 people (67%) found this review helpful"
                          hoặc "No ratings yet"
    Output: DataFrame cùng index, 3 cột:
            helpful_yes    int, số người thấy hữu ích (No ratings yet → 0)
            helpful_total  int, số người đã đánh giá (No ratings yet → 0)
            helpful_ratio  float64, (yes + 1) / (total + 2)
    Lỗi:    ValueError nếu có chuỗi không khớp mẫu và không phải "No ratings yet"
    """
    # 1. Lấy 2 nhóm số; dòng không khớp → NaN
    parts = helpful_raw.str.extract(HELPFUL_PATTERN)
    # 2. Chỉ "No ratings yet" mới được thành 0; dạng lạ khác → báo lỗi, không lặng lẽ điền
    unmatched = parts[0].isna() & helpful_raw.ne(NO_RATINGS)
    if unmatched.any():
        raise ValueError(f"helpful dạng lạ: {helpful_raw[unmatched].unique()[:5]}")
    # 3. Bỏ dấu phẩy hàng nghìn → số; No ratings yet → 0; ép int thường
    counts = parts.apply(lambda col: col.str.replace(",", "", regex=False)).fillna("0").astype("int64")
    yes, total = counts[0], counts[1]
    return pd.DataFrame(
        {
            "helpful_yes": yes,
            "helpful_total": total,
            "helpful_ratio": (yes + 1) / (total + 2),  # Laplace: chưa có phiếu → 0,5
        },
        index=helpful_raw.index,
    )


def dedup_user_items(user_items: pd.DataFrame) -> pd.DataFrame:
    """Mỗi cặp (user_id, item_id) chỉ giữ 1 dòng.

    Input:  user_items - bảng dài, cột user_id, item_id, playtime_forever, playtime_2weeks
                         (có cặp trùng; vài cặp trùng nhưng khác playtime)
    Output: bảng cùng cột, không còn cặp (user_id, item_id) trùng;
            cặp trùng khác playtime → giữ giá trị LỚN NHẤT (giờ chơi tích lũy không giảm,
            bản lớn hơn là lần thu thập sau)
    """
    return user_items.groupby(["user_id", "item_id"], observed=True, as_index=False).agg(
        playtime_forever=("playtime_forever", "max"),
        playtime_2weeks=("playtime_2weeks", "max"),
    )


def dedup_rows(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Bỏ dòng trùng hoàn toàn, in số dòng đã bỏ.

    Input:  df - bảng bất kỳ; name - tên bảng để in
    Output: bảng không còn dòng trùng hoàn toàn (index đánh lại từ 0)
    """
    out = df.drop_duplicates(ignore_index=True)
    print(f"{name}: bỏ {len(df) - len(out):,} dòng trùng → còn {len(out):,}")
    return out


# TODO A: regex nguyên từ \b(?:...)\b gồm beta, test, testing, sdk, editor, server (nhớ chữ r)
NON_GAME_PATTERN = r"\b(?:beta|test|testing|sdk|editor|server)\b"
NON_GAME_MAX_PLAY_RATE = 0.3  # app có > 30% người sở hữu từng mở → coi là được chơi thật


def find_non_games(user_items: pd.DataFrame, items: pd.DataFrame) -> pd.DataFrame:
    """Tìm app không phải game: tên giống công cụ/bản test VÀ ít người từng mở.

    Input:  user_items - bảng (user_id, item_id, playtime_forever, ...) đã bỏ trùng
            items      - bảng (item_id, item_name)
    Output: bảng các app bị loại, cột item_id, item_name, owners, play_rate,
            sắp xếp theo owners giảm dần (để in ra kiểm tra bằng mắt)
    """
    stats = user_items.groupby("item_id", observed=True).agg(
        owners=("user_id", "size"),
        play_rate=("playtime_forever", lambda x: (x > 0).mean()),
    ).reset_index()
    stats["item_id"] = stats["item_id"].astype(str)
    stats = stats.merge(items.assign(item_id=items["item_id"].astype(str)), on="item_id")

    name_match = stats["item_name"].str.contains(NON_GAME_PATTERN, case=False, na=False)
    # TODO B: kết hợp name_match với điều kiện play_rate < NON_GAME_MAX_PLAY_RATE
    #         (so sánh cột với hằng số → Series bool; ghép bằng &, mỗi điều kiện trong ngoặc)
    is_non_game = name_match & (stats["play_rate"] < NON_GAME_MAX_PLAY_RATE)
    return stats[is_non_game].sort_values("owners", ascending=False)


def main_games() -> None:
    """Đọc games.parquet, làm sạch giá, in thống kê kiểm tra, lưu processed."""
    games = pd.read_parquet(INTERIM_DIR / "games.parquet")
    price_raw = games["price"]
    # 6. Bỏ cột price cũ, nối ngang 3 cột mới theo index (giữ id và các cột khác)
    games = pd.concat([games.drop(columns="price"), clean_price(price_raw)], axis=1)

    # 7. Kiểm tra: so với s16b (5,9% / 89,8% / 4,3%, tính sau khi bỏ id trùng)
    paid = ~games["is_free"] & ~games["price_missing"]
    print(f"miễn phí: {games['is_free'].mean():.1%} | "
          f"trả tiền: {paid.mean():.1%} | thiếu: {games['price_missing'].mean():.1%}")
    leftover = price_raw[games["price_missing"] & price_raw.notna()]
    print("Chuỗi gốc thành NaN (kiểm tra không bỏ sót 'free'):")
    print(leftover.value_counts().to_string())

    # s21a: bỏ dòng thiếu id (không nối được với bảng nào) và id trùng (giữ bản đầu)
    n0 = len(games)
    games = games.dropna(subset=["id"]).drop_duplicates(subset="id", ignore_index=True)
    print(f"games: bỏ {n0 - len(games)} dòng thiếu id / trùng id")
    assert games["id"].is_unique

    # 8. Lưu
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    games.to_parquet(PROCESSED_DIR / "games_clean.parquet", index=False)
    print(f"Đã lưu {len(games):,} dòng × {games.shape[1]} cột")


def main_reviews() -> None:
    """Đọc reviews.parquet, làm sạch ngày đăng, in kiểm tra, lưu processed."""
    reviews = dedup_rows(pd.read_parquet(INTERIM_DIR / "reviews.parquet"), "reviews")
    n_before = len(reviews)
    reviews = pd.concat(
        [
            reviews.drop(columns=["posted", "helpful"]),
            clean_posted(reviews["posted"]),
            clean_helpful(reviews["helpful"]),
        ],
        axis=1,
    )
    assert len(reviews) == n_before  # concat không được làm đổi số dòng

    # Kiểm tra: không còn NaT, ngày muộn nhất không vượt ngày thu thập
    d = reviews["posted_date"]
    print(f"NaT: {d.isna().sum()} | điền năm: {reviews['year_imputed'].sum():,} "
          f"({reviews['year_imputed'].mean():.1%}) | từ {d.min():%Y-%m-%d} đến {d.max():%Y-%m-%d}")
    print("Số review theo năm:")
    print(d.dt.year.value_counts().sort_index().to_string())

    # Kiểm tra helpful: số review có phiếu, ràng buộc yes ≤ total, phân bố số phiếu
    rated = reviews["helpful_total"] > 0
    print(f"có đánh giá: {rated.sum():,} ({rated.mean():.1%}) | "
          f"yes > total: {(reviews['helpful_yes'] > reviews['helpful_total']).sum()} | "
          f"total max: {reviews['helpful_total'].max():,}")
    print("Phân vị helpful_total (review có đánh giá):")
    print(reviews.loc[rated, "helpful_total"].quantile([0.5, 0.75, 0.9, 0.99]).to_string())

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    reviews.to_parquet(PROCESSED_DIR / "reviews_clean.parquet", index=False)
    print(f"Đã lưu {len(reviews):,} dòng × {reviews.shape[1]} cột")


def main_interactions() -> None:
    """Đọc user_items.parquet, bỏ cặp (user, game) trùng, lưu processed."""
    user_items = pd.read_parquet(INTERIM_DIR / "user_items.parquet")
    clean = dedup_user_items(user_items)
    assert not clean.duplicated(["user_id", "item_id"]).any()
    print(f"user_items: {len(user_items):,} → {len(clean):,} dòng "
          f"(bỏ {len(user_items) - len(clean):,} cặp trùng); user: {clean['user_id'].nunique():,}")

    # s21b: loại app không phải game (bản test/beta/SDK/server/editor ít người mở)
    non_games = find_non_games(clean, pd.read_parquet(INTERIM_DIR / "items.parquet"))
    print(f"Loại {len(non_games)} app không phải game:")
    print(non_games.head(30).to_string(index=False))
    n_before = len(clean)
    clean = clean[~clean["item_id"].astype(str).isin(non_games["item_id"])].reset_index(drop=True)
    print(f"user_items: bỏ {n_before - len(clean):,} dòng app không phải game → còn {len(clean):,}")
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    clean.to_parquet(PROCESSED_DIR / "user_items_clean.parquet", index=False)

    # s23: lọc k-core → file riêng (bản clean đầy đủ vẫn giữ cho demo / thống kê)
    core, n_round = k_core(clean, K_CORE_USER, K_CORE_ITEM)
    # TODO F: bỏ category không còn dùng ở 2 cột user_id, item_id của core
    #         (nếu không, .cat.codes khi dựng ma trận ở s24 sẽ tạo hàng/cột rỗng — xem PROGRESS s21a)
    #         API: core[col].cat.remove_unused_categories()
    for col in ["user_id", "item_id"]:
        core[col] = core[col].cat.remove_unused_categories()
    assert core.groupby("user_id", observed=True).size().min() >= K_CORE_USER
    assert core.groupby("item_id", observed=True).size().min() >= K_CORE_ITEM
    print(f"k-core (user ≥ {K_CORE_USER}, game ≥ {K_CORE_ITEM}): {n_round} vòng | "
          f"dòng {len(core):,} ({len(core) / len(clean):.1%}) | "
          f"user {core['user_id'].nunique():,} | game {core['item_id'].nunique():,} | "
          f"category user {len(core['user_id'].cat.categories):,}")
    core.to_parquet(PROCESSED_DIR / "user_items_core.parquet", index=False)


K_CORE_USER = 5  # ≥ 5 game: giữ 20% làm test vẫn còn ≥ 1 game test và ≥ 4 game train
K_CORE_ITEM = 5  # ≥ 5 người sở hữu: đủ để tính độ giống item-item đáng tin hơn


def k_core(user_items: pd.DataFrame, k_user: int, k_item: int) -> tuple[pd.DataFrame, int]:
    """Lọc lặp đến khi mọi user có ≥ k_user game và mọi game có ≥ k_item người sở hữu.

    Input:  user_items - bảng (user_id, item_id, ...) đã bỏ trùng
            k_user, k_item - ngưỡng tối thiểu
    Output: (bảng đã lọc với index đánh lại, số vòng lặp đã chạy)
    """
    df = user_items
    n_round = 0
    while True:
        n_round += 1
        user_cnt = df.groupby("user_id", observed=True)["item_id"].transform("size")  # số game của user ở mỗi dòng
        item_cnt = df.groupby("item_id", observed=True)["user_id"].transform("size")  # số người sở hữu game ở mỗi dòng
        # TODO E: mặt nạ bool giữ dòng mà CẢ user lẫn game đều đạt ngưỡng
        keep = (user_cnt >= k_user) & (item_cnt >= k_item)
        if keep.all():  # không còn dòng nào bị bỏ → ổn định, dừng
            break
        df = df[keep]
    return df.reset_index(drop=True), n_round


def tag_set(genres, tags) -> list[str]:
    """Gộp genres và tags của MỘT game thành danh sách tag không trùng.

    Input:  genres, tags - mảng chuỗi (numpy array) hoặc None nếu thiếu
    Output: list tag đã sắp xếp, đã đổi "&amp;" → "&", không trùng
            ví dụ (["Action"], ["Action", "Co-op"]) → ["Action", "Co-op"]
    """
    all_tags = list(genres if genres is not None else []) + list(tags if tags is not None else [])
    # TODO C: trả về list đã sắp xếp các tag sau khi html.unescape, không trùng
    #         (gợi ý: set comprehension {... for t in all_tags} rồi sorted(...))
    return sorted({html.unescape(t) for t in all_tags})


def build_tag_matrix(games: pd.DataFrame) -> tuple[sp.csr_matrix, list[str]]:
    """Dựng ma trận thưa multi-hot game × tag.

    Input:  games - bảng có cột genres, tags (mỗi ô là mảng chuỗi hoặc None)
    Output: (X, tag_names)
            X         - CSR shape (số game, số tag), X[i, j] = 1 nếu game i có tag j;
                        thứ tự dòng = thứ tự dòng của games
            tag_names - tên cột của X
    """
    tag_lists = [tag_set(g, t) for g, t in zip(games["genres"], games["tags"])]
    mlb = MultiLabelBinarizer(sparse_output=True)
    # TODO D: fit_transform tag_lists bằng mlb → X (ép kiểu CSR, dtype float32)
    X = mlb.fit_transform(tag_lists).astype(float32, copy=False).tocsr()
    return X, list(mlb.classes_)


def main_tags() -> None:
    """Dựng ma trận game × tag từ games_clean, in kiểm tra, lưu .npz + danh sách id/tag."""
    games = pd.read_parquet(PROCESSED_DIR / "games_clean.parquet", columns=["id", "app_name", "genres", "tags"])
    X, tag_names = build_tag_matrix(games)
    n_tags = X.getnnz(axis=1)  # số tag mỗi game
    print(f"Ma trận: {X.shape[0]:,} game × {X.shape[1]} tag | nnz {X.nnz:,} | "
          f"mật độ {X.nnz / (X.shape[0] * X.shape[1]):.2%} | game 0 tag: {(n_tags == 0).sum():,}")
    print("Tên có '&':", [t for t in tag_names if "&" in t])  # không còn '&amp;'
    i = games.index[games["app_name"] == "Portal 2"][0]
    print("Portal 2:", [tag_names[j] for j in X[i].indices])

    sp.save_npz(PROCESSED_DIR / "game_tags.npz", X)
    games[["id"]].to_parquet(PROCESSED_DIR / "game_tags_rows.parquet", index=False)  # dòng i ↔ id
    pd.Series(tag_names, name="tag").to_frame().to_parquet(PROCESSED_DIR / "game_tags_cols.parquet", index=False)


def interaction_score(playtime_min: pd.Series) -> pd.Series:
    """Điểm tương tác từ giờ chơi: 1 + log1p(phút).

    Input:  playtime_min - Series số phút (>= 0)
    Output: Series float32 cùng index; 0 phút → 1.0 (sở hữu vẫn là bằng chứng),
            log nén đuôi dài (s14, s17: tỉ lệ recommend bão hòa từ ~20 giờ)
    Ghi chú: tính độc lập từng dòng → không rò rỉ, làm trước khi chia được.
             Chuẩn hóa theo game (cần thống kê) phải fit trên train, làm ở bước mô hình.
    """
    return (1 + np.log1p(playtime_min)).astype("float32")


def main_split() -> None:
    """s24: thêm điểm tương tác vào user_items_core, chia train/val/test theo user, lưu processed."""
    core = pd.read_parquet(PROCESSED_DIR / "user_items_core.parquet")
    core["score"] = interaction_score(core["playtime_forever"])
    core["played"] = core["playtime_forever"] > 0

    train, val, test = split_all(core, seed=42)

    # Kiểm tra: đủ dòng, không cặp nào nằm ở 2 tập, mọi user có mặt ở cả 3 tập
    keys = ["user_id", "item_id"]
    assert len(train) + len(val) + len(test) == len(core)
    assert not pd.concat([train, val, test])[keys].duplicated().any()
    assert train["user_id"].nunique() == val["user_id"].nunique() == test["user_id"].nunique() \
        == core["user_id"].nunique()
    for name, df in [("train", train), ("val", val), ("test", test)]:
        print(f"{name}: {len(df):,} dòng ({len(df) / len(core):.1%}) | "
              f"game: {df['item_id'].nunique():,} | đã mở: {df['played'].mean():.1%}")
        df.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)

    # Game có ở val/test nhưng không ở train: mô hình CF không thể gợi ý → cần biết bao nhiêu
    train_items = set(train["item_id"])
    for name, df in [("val", val), ("test", test)]:
        unseen = ~df["item_id"].isin(train_items)
        print(f"{name}: {unseen.sum():,} dòng ({unseen.mean():.2%}) có game không xuất hiện ở train")


def main() -> None:
    """Chạy toàn bộ bước làm sạch GĐ3."""
    main_games()
    main_reviews()
    main_interactions()
    main_tags()
    main_split()


if __name__ == "__main__":
    main()
