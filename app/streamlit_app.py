"""GĐ8 (s45–s48): demo hệ gợi ý game Steam.

Chạy từ thư mục gốc repo (sau khi đã chạy pipeline GĐ3–GĐ6, xem README):
    streamlit run app/streamlit_app.py

Hai chế độ:
- User có sẵn: hiện thư viện (train + val) và top-10 mà từng mô hình đã gợi ý khi chấm test
  (đọc data/processed/test_recs/), đánh dấu game trúng đáp án test.
- User mới (cold start): tự chọn vài game mình thích → Item-KNN / Content-based / Most Popular
  tính ngay trên mô hình fit bằng train + val. Tùy chọn gợi ý cả game mới chưa ai sở hữu
  (item cold start, chỉ content-based làm được).
"""
import html
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
from scipy.sparse import csr_matrix, load_npz
from sklearn.feature_extraction.text import TfidfTransformer
from sklearn.preprocessing import normalize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))  # để import được src/ khi chạy bằng streamlit

from src.models.item_knn import ItemKNN  # noqa: E402
from src.tuning import RECS_DIR, load_best, load_recs  # noqa: E402

PROCESSED = ROOT / "data" / "processed"
INTERIM = ROOT / "data" / "interim"
K = 10

MODEL_LABELS = {
    "reranker_all": "Reranker (Random Forest)",
    "hybrid": "Hybrid (User + Item + Content)",
    "user_knn": "User-KNN",
    "item_knn": "Item-KNN",
    "association_rules": "Luật kết hợp",
    "kmeans": "K-means",
    "most_popular": "Most Popular",
    "content_based": "Content-based",
    "most_played": "Most Played",
    "random": "Random",
}
GROUPS = {"≤10": (0, 10), "11–50": (11, 50), "51–200": (51, 200), ">200": (201, 10**9)}


# ------------------------------------------------------------------ nạp dữ liệu (một lần)
@st.cache_resource(show_spinner="Đang nạp dữ liệu…")
def load_data():
    cols = ["user_id", "item_id", "playtime_forever", "played", "score"]
    train = pd.read_parquet(PROCESSED / "train.parquet", columns=cols)
    val = pd.read_parquet(PROCESSED / "val.parquet", columns=cols)
    test = pd.read_parquet(PROCESSED / "test.parquet", columns=["user_id", "item_id", "played"])
    history = pd.concat([train, val], ignore_index=True)
    for df in (history, test):
        df["user_id"] = df["user_id"].astype(str)
        df["item_id"] = df["item_id"].astype(str)

    games = pd.read_parquet(PROCESSED / "games_clean.parquet",
                            columns=["id", "app_name", "genres", "price", "is_free", "release_date"])
    games = games.dropna(subset=["id"]).drop_duplicates("id").set_index("id")
    games["year"] = pd.to_datetime(games["release_date"], errors="coerce").dt.year
    items = pd.read_parquet(INTERIM / "items.parquet")
    names = games["app_name"].astype(str).to_dict()
    names.update(dict(zip(items["item_id"].astype(str), items["item_name"].astype(str))))

    owners = history["item_id"].value_counts()
    lib_size = history["user_id"].value_counts()
    return {
        "history": history,
        "library": history.groupby("user_id")["item_id"].agg(list).to_dict(),
        "user_rows": history.groupby("user_id").indices,   # user → vị trí dòng trong history
        "test": test.groupby("user_id").agg(items=("item_id", set)).to_dict()["items"],
        "test_played": test[test["played"]].groupby("user_id")["item_id"].agg(set).to_dict(),
        "games": games,
        "names": names,
        "owners": owners,
        "lib_size": lib_size,
    }


@st.cache_resource(show_spinner="Đang nạp top-10 đã chấm trên test…")
def load_test_recs():
    """Top-10 test của các mô hình đã chạy; mô hình chưa có file thì bỏ qua."""
    return {name: load_recs(name) for name in MODEL_LABELS
            if (RECS_DIR / f"{name}.parquet").exists()}


@st.cache_resource(show_spinner="Đang nạp tag và luật kết hợp…")
def load_content():
    """TF-IDF tag cho TOÀN BỘ catalog (IDF học trên game có trong train + val)."""
    data = load_data()
    tags = load_npz(PROCESSED / "game_tags.npz").tocsr()
    rows = pd.read_parquet(PROCESSED / "game_tags_rows.parquet")["id"].astype(str).to_numpy()
    tag_names = pd.read_parquet(PROCESSED / "game_tags_cols.parquet").iloc[:, 0].astype(str).to_numpy()
    known = np.isin(rows, data["owners"].index.to_numpy())
    has_tag = np.asarray(tags.sum(axis=1)).ravel() > 0
    transformer = TfidfTransformer().fit(tags[known & has_tag])
    tfidf = normalize(transformer.transform(tags)).tocsr()

    rules_path = PROCESSED / "association_rules.parquet"
    rules = pd.read_parquet(rules_path) if rules_path.exists() else pd.read_csv(
        ROOT / "reports" / "association_rules_top50.csv", dtype={"antecedent_item": str, "consequent_item": str})
    rules = rules.sort_values("confidence", ascending=False)
    return {
        "tfidf": tfidf,
        "row_of": {g: i for i, g in enumerate(rows)},
        "ids": rows,
        "known": known & has_tag,
        "has_tag": has_tag,
        "tag_names": tag_names,
        "tags": tags,
        "rules": rules.groupby("consequent_item")[["antecedent_item", "confidence"]]
                      .apply(lambda d: list(zip(d["antecedent_item"], d["confidence"]))).to_dict(),
    }


@st.cache_resource(show_spinner="Đang fit Item-KNN trên train + val (khoảng 1 phút)…")
def load_item_knn():
    k = load_best("item_knn", ["n_neighbors"])["n_neighbors"]
    history = load_data()["history"]
    model = ItemKNN(n_neighbors=k).fit(history)
    model.item_ids = model.item_ids.astype(str)
    model.item_to_idx = {g: i for i, g in enumerate(model.item_ids)}
    return model


# ------------------------------------------------------------------ gợi ý cho user mới
def top_k(scores, ids, exclude, k=K):
    scores = scores.copy()
    mask = np.isin(ids, list(exclude))
    scores[mask] = 0
    candidates = np.flatnonzero(scores > 0)
    order = np.lexsort((ids[candidates], -scores[candidates]))
    return ids[candidates[order[:k]]].tolist()


def recommend_new_user(method, liked, include_new):
    data = load_data()
    if method == "Most Popular":
        return [g for g in data["owners"].index if g not in liked][:K]
    if method == "Item-KNN":
        model = load_item_knn()
        vec = np.zeros(len(model.item_ids), dtype=np.float32)
        vec[[model.item_to_idx[g] for g in liked if g in model.item_to_idx]] = 1.0
        scores = csr_matrix(vec) @ model.item_similarity
        return top_k(scores.toarray().ravel(), model.item_ids, liked)
    # Content-based: hồ sơ = trung bình vector TF-IDF tag của game đã chọn.
    content = load_content()
    rows = [content["row_of"][g] for g in liked if g in content["row_of"]]
    if not rows:
        return []
    profile = normalize(csr_matrix(content["tfidf"][rows].sum(axis=0)))
    scores = (content["tfidf"] @ profile.T).toarray().ravel()
    allowed = content["has_tag"] if include_new else content["known"]
    scores[~allowed] = 0
    return top_k(scores, content["ids"], liked)


# ------------------------------------------------------------------ lý do gợi ý
def library_tags(library, top_n=12):
    content = load_content()
    rows = [content["row_of"][g] for g in library if g in content["row_of"]]
    if not rows:
        return set()
    counts = np.asarray(content["tags"][rows].sum(axis=0)).ravel()
    top = np.argsort(-counts)[:top_n]
    return set(content["tag_names"][top[counts[top] > 0]])


def reasons(item, library, top_tags, knn=None):
    data, content = load_data(), load_content()
    names, out = data["names"], []
    lib = set(library)

    for antecedent, confidence in content["rules"].get(item, []):
        if antecedent in lib:
            out.append(f"Người có {names.get(antecedent, antecedent)} thường có game này "
                       f"(độ tin cậy {confidence:.0%})")
            break

    if knn is not None and item in knn.item_to_idx:
        col = knn.item_similarity[:, knn.item_to_idx[item]].toarray().ravel()
        best, best_sim = None, 0.0
        for g in lib:
            idx = knn.item_to_idx.get(g)
            if idx is not None and col[idx] > best_sim:
                best, best_sim = g, col[idx]
        if best is not None:
            out.append(f"Cùng nhóm người chơi với {names.get(best, best)} (cosine {best_sim:.2f})")

    row = content["row_of"].get(item)
    if row is not None:
        item_tags = set(content["tag_names"][content["tags"][row].indices])
        shared = sorted(item_tags & top_tags)
        if shared:
            out.append("Tag giống thư viện: " + ", ".join(shared[:4]))

    owners = data["owners"].get(item, 0)
    if not out:
        out.append(f"Phổ biến: {owners:,} người sở hữu".replace(",", ".") if owners else "Game mới, chưa ai sở hữu (gợi ý theo tag)")
    return " · ".join(out[:2])


def price_text(row):
    if row is None:
        return "?"
    if bool(row["is_free"]):
        return "Miễn phí"
    return f"${row['price']:.2f}" if pd.notna(row["price"]) else "?"


def recs_table(recs, library, answers=None, played=None, knn=None):
    data = load_data()
    games, names = data["games"], data["names"]
    top_tags = library_tags(library)
    rows = []
    for rank, item in enumerate(recs, start=1):
        meta = games.loc[item] if item in games.index else None
        genres = meta["genres"] if meta is not None else None
        row = {
            "item_id": item,
            "Hạng": rank,
            "Game": names.get(item, item),
            "Thể loại": ", ".join(genres) if genres is not None and len(genres) else "",
            "Giá": price_text(meta),
            "Năm": int(meta["year"]) if meta is not None and pd.notna(meta["year"]) else None,
            "Người sở hữu": int(data["owners"].get(item, 0)),
            "Lý do gợi ý": reasons(item, library, top_tags, knn),
        }
        if answers is not None:
            row["Trúng test"] = "▶ đã mở" if item in played else ("✓" if item in answers else "")
        rows.append(row)
    df = pd.DataFrame(rows)
    if not df.empty:
        df["Năm"] = df["Năm"].astype("Int64")
    return df


STEAM_CDN = "https://cdn.cloudflare.steamstatic.com/steam/apps/{}/{}"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Rajdhani:wght@600;700&display=swap');
:root { --bg:#1b2838; --deep:#171a21; --panel:#16202d; --line:#2a475e; --text:#c7d5e0;
        --muted:#8f98a0; --accent:#66c0f4; --buy:#beee11; --buybg:#4c6b22; --hit:#5ba32b; }
.stApp { background: radial-gradient(1200px 500px at 70% -10%, #2a475e 0%, rgba(42,71,94,0) 60%),
         linear-gradient(180deg, var(--bg) 0%, var(--deep) 100%); }
[data-testid="stSidebar"] { background: var(--deep); border-right: 1px solid #000; }
[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1280px; }
.hero h1 { font-family:'Rajdhani',sans-serif; font-weight:700; font-size:2.6rem; letter-spacing:.5px;
           color:#fff; margin:0; line-height:1.05; }
.hero p { color:var(--muted); margin:.3rem 0 1.2rem; font-size:.95rem; }
.section { font-family:'Rajdhani',sans-serif; font-weight:700; font-size:1.35rem; color:#fff;
           margin:1.2rem 0 .6rem; }
.section small { font-family:'Source Sans Pro',sans-serif; font-weight:400; font-size:.85rem;
                 color:var(--muted); margin-left:.5rem; }
.img { background-size:cover; background-position:center; position:relative; }
.tags { display:flex; flex-wrap:wrap; gap:4px; margin:.35rem 0; }
.tags span { background:rgba(103,193,245,.15); color:var(--accent); font-size:.72rem;
             padding:1px 7px; border-radius:2px; }
.price { background:var(--buybg); color:var(--buy); font-weight:600; font-size:.85rem;
         padding:3px 8px; border-radius:2px; white-space:nowrap; }
.price.free { background:#2f3c4b; color:#fff; }
.reason { color:var(--text); font-size:.82rem; line-height:1.35; }
.meta { color:var(--muted); font-size:.75rem; }
.badge { position:absolute; top:8px; right:8px; background:var(--hit); color:#fff; font-size:.72rem;
         font-weight:600; padding:2px 8px; border-radius:2px; box-shadow:0 2px 6px rgba(0,0,0,.5); }
.rank { position:absolute; left:0; bottom:0; font-family:'Rajdhani',sans-serif; font-weight:700;
        font-size:1.5rem; color:#fff; background:rgba(0,0,0,.6); padding:0 10px;
        clip-path:polygon(0 0, 100% 0, calc(100% - 10px) 100%, 0 100%); }
.feat { display:grid; grid-template-columns: 1.6fr 1fr; background:var(--panel);
        box-shadow:0 0 0 1px #000, 0 10px 30px rgba(0,0,0,.45); margin-bottom:1.2rem; }
.feat .img { min-height:260px; }
.feat .info { padding:1.1rem 1.3rem; display:flex; flex-direction:column; gap:.4rem;
              background:linear-gradient(135deg, #2a475e 0%, var(--panel) 70%); }
.feat .kicker { color:var(--accent); font-size:.85rem; }
.feat h2 { font-family:'Rajdhani',sans-serif; font-weight:700; color:#fff; font-size:clamp(1.4rem, 2.2vw, 2rem);
           line-height:1.05; margin:0; padding:0; display:-webkit-box; -webkit-line-clamp:3;
           -webkit-box-orient:vertical; overflow:hidden; }
.feat .reason { font-size:.92rem; }
.feat .foot { margin-top:auto; display:flex; justify-content:space-between; align-items:center; }
.grid { display:grid; grid-template-columns:repeat(3, 1fr); gap:12px; }
.cap { background:var(--panel); box-shadow:0 0 0 1px #000; display:flex; flex-direction:column;
       transition: transform .12s ease, box-shadow .12s ease; }
.cap:hover { transform:translateY(-2px); box-shadow:0 0 0 1px var(--accent), 0 8px 20px rgba(0,0,0,.5); }
.cap .img { aspect-ratio: 460 / 215; }
.cap .body { padding:.55rem .7rem .7rem; display:flex; flex-direction:column; gap:.15rem; flex:1; }
.cap .title { color:#fff; font-weight:600; font-size:.95rem; line-height:1.2; }
.cap .foot { margin-top:auto; padding-top:.4rem; display:flex; justify-content:space-between;
             align-items:center; }
.cap.hit, .feat.hit { box-shadow:0 0 0 2px var(--hit); }
.score { display:flex; gap:10px; margin:.2rem 0 .8rem; flex-wrap:wrap; }
.score div { background:var(--panel); box-shadow:0 0 0 1px #000; padding:.45rem .9rem; min-width:120px; }
.score b { display:block; font-family:'Rajdhani',sans-serif; font-size:1.7rem; color:#fff; line-height:1; }
.score span { color:var(--muted); font-size:.78rem; }
.lib { max-height:520px; overflow-y:auto; padding-right:4px; }
.row { display:grid; grid-template-columns:92px 1fr; gap:10px; align-items:center;
       padding:6px; background:rgba(0,0,0,.18); margin-bottom:4px; }
.row .img { width:92px; height:35px; }
.row .name { color:#fff; font-size:.85rem; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bar { height:4px; background:#0e141b; margin:4px 0 2px; }
.bar i { display:block; height:4px; background:linear-gradient(90deg, #1a9fff, var(--accent)); }
@media (max-width: 1100px) { .grid { grid-template-columns:repeat(2, 1fr); } }
@media (max-width: 800px) { .feat { grid-template-columns:1fr; } .feat .img { min-height:180px; }
                            .grid { grid-template-columns:1fr; } }
@media (prefers-reduced-motion: reduce) { .cap { transition:none; } .cap:hover { transform:none; } }
</style>
"""


def esc(text):
    # $ bị Streamlit hiểu là công thức toán → đổi sang mã HTML.
    return html.escape(str(text)).replace("$", "&#36;")


def image_style(item, kind="header.jpg"):
    """Ảnh bìa Steam; game không có ảnh thì lộ nền gradient phía sau."""
    return (f"background-image:url('{STEAM_CDN.format(item, kind)}'),"
            "linear-gradient(135deg,#2a475e,#171a21)")


def price_html(price):
    if price == "?":
        return ""
    cls = "price free" if price == "Miễn phí" else "price"
    return f'<span class="{cls}">{esc(price)}</span>'


def tags_html(genres, limit):
    chips = [g.strip() for g in genres.split(",") if g.strip()][:limit] if genres else []
    return '<div class="tags">' + "".join(f"<span>{esc(g)}</span>" for g in chips) + "</div>"


def badge_html(hit):
    if not hit:
        return ""
    label = "Đã chơi" if hit.startswith("▶") else "Có trong thư viện"
    return f'<span class="badge">✓ {label}</span>'


def meta_text(row):
    parts = [] if pd.isna(row["Năm"]) else [str(row["Năm"])]
    owners = row["Người sở hữu"]
    parts.append(f"{owners:,} người sở hữu".replace(",", ".") if owners else "Chưa ai sở hữu")
    return " · ".join(parts)


def show_recs(df, title):
    """Game #1 thành thẻ nổi bật, 9 game còn lại xếp lưới; có nút xem dạng bảng."""
    head, toggle = st.columns([4, 1])
    head.markdown(f'<div class="section">{esc(title)}</div>', unsafe_allow_html=True)
    view = toggle.segmented_control("Hiển thị", ["Thẻ", "Bảng"], default="Thẻ",
                                    key="view", label_visibility="collapsed")
    if view == "Bảng":
        table = df.drop(columns="item_id")
        table["Năm"] = table["Năm"].astype("string").fillna("—")
        table["Giá"] = table["Giá"].replace("?", "—")
        st.dataframe(table, hide_index=True, width="stretch")
        return

    rows = df.to_dict("records")
    first, rest = rows[0], rows[1:]
    hit = first.get("Trúng test", "")
    feat = (
        f'<div class="feat{" hit" if hit else ""}">'
        f'<div class="img" style="{image_style(first["item_id"])}">{badge_html(hit)}</div>'
        f'<div class="info"><div class="kicker">Gợi ý số 1 cho bạn</div>'
        f'<h2>{esc(first["Game"])}</h2>{tags_html(first["Thể loại"], 5)}'
        f'<div class="reason">{esc(first["Lý do gợi ý"])}</div>'
        f'<div class="foot"><span class="meta">{esc(meta_text(first))}</span>{price_html(first["Giá"])}</div>'
        f"</div></div>"
    )
    cards = []
    for row in rest:
        hit = row.get("Trúng test", "")
        cards.append(
            f'<div class="cap{" hit" if hit else ""}">'
            f'<div class="img" style="{image_style(row["item_id"])}">'
            f'<span class="rank">#{row["Hạng"]}</span>{badge_html(hit)}</div>'
            f'<div class="body"><div class="title">{esc(row["Game"])}</div>{tags_html(row["Thể loại"], 3)}'
            f'<div class="reason">{esc(row["Lý do gợi ý"])}</div>'
            f'<div class="foot"><span class="meta">{esc(meta_text(row))}</span>{price_html(row["Giá"])}</div>'
            f"</div></div>"
        )
    st.markdown(feat + '<div class="grid">' + "".join(cards) + "</div>", unsafe_allow_html=True)


def show_library(user, limit=40):
    """Thư viện kiểu trang game của tôi: ảnh nhỏ + thanh giờ chơi.

    Lấy đúng các dòng của `user` trong train + val (lọc theo item_id trên cả bảng sẽ
    lấy nhầm giờ chơi của người chơi khác có cùng game).
    """
    data = load_data()
    rows_of_user = data["user_rows"][user]
    lib = data["history"].iloc[rows_of_user].sort_values("playtime_forever", ascending=False)
    top = max(lib["playtime_forever"].max(), 1)
    rows = []
    for item, minutes in zip(lib["item_id"].head(limit), lib["playtime_forever"].head(limit)):
        hours = f"{minutes / 60:,.1f} giờ".replace(",", " ").replace(".", ",") if minutes else "Chưa chơi"
        rows.append(
            f'<div class="row"><div class="img" style="{image_style(item, "capsule_184x69.jpg")}"></div>'
            f'<div><div class="name">{esc(data["names"].get(item, item))}</div>'
            f'<div class="bar"><i style="width:{100 * minutes / top:.1f}%"></i></div>'
            f'<span class="meta">{hours}</span></div></div>'
        )
    more = f'<div class="meta">… và {len(lib) - limit} game khác</div>' if len(lib) > limit else ""
    st.markdown(f'<div class="lib">{"".join(rows)}{more}</div>', unsafe_allow_html=True)


def show_score(cells):
    st.markdown('<div class="score">' + "".join(
        f"<div><b>{esc(value)}</b><span>{esc(label)}</span></div>" for value, label in cells) + "</div>",
        unsafe_allow_html=True)


# ------------------------------------------------------------------ giao diện
def page_existing_user():
    data, test_recs = load_data(), load_test_recs()
    if not test_recs:
        st.error("Chưa có top-10 của mô hình nào trong data/processed/test_recs/. "
                 "Chạy các mô hình GĐ5–GĐ6 theo README rồi mở lại demo.")
        return

    typed = st.sidebar.text_input("Tìm theo user_id", placeholder="ví dụ 76561197970982479").strip()
    c1, c2, c3 = st.columns([1.3, 1.2, 1.2])
    # Số game mô hình được biết = train + val (khoảng 80% thư viện, 20% còn lại giấu làm đáp án test).
    group = c1.segmented_control("Số game mô hình được biết", list(GROUPS), default="11–50",
                                 disabled=bool(typed))
    lo, hi = GROUPS[group or "11–50"]
    sizes = data["lib_size"]
    pool = sorted(sizes[(sizes >= lo) & (sizes <= hi)].index)
    sample = list(np.random.default_rng(42).choice(pool, size=min(200, len(pool)), replace=False))
    # Đang tìm theo user_id ở thanh bên thì khóa ô chọn để không hiện một người chơi khác.
    user = c2.selectbox("Người chơi", [typed] if typed else sample, disabled=bool(typed),
                        help="200 người chơi ngẫu nhiên trong nhóm đã chọn; "
                             "xóa ô tìm kiếm ở thanh bên để chọn lại")
    available = [m for m in MODEL_LABELS if m in test_recs]
    model = c3.selectbox("Mô hình gợi ý", available, format_func=MODEL_LABELS.get)
    if user not in data["library"]:
        st.warning(f"Không tìm thấy người chơi {user}. Chỉ người chơi có từ 5 game trở lên mới có trong dữ liệu.")
        return

    library = data["library"][user]
    answers = data["test"].get(user, set())
    played = data["test_played"].get(user, set())
    recs = test_recs[model].get(user, [])
    hits = sum(g in answers for g in recs)
    show_score([(f"{hits}/10", "gợi ý trúng game người chơi thật sự có"),
                (len(answers), f"game bị giấu để kiểm tra ({len(played)} đã chơi)"),
                (len(library), "game mô hình được biết")])

    left, right = st.columns([1, 2.6], gap="large")
    with left:
        st.markdown(f'<div class="section">Thư viện<small>{len(library)} game</small></div>',
                    unsafe_allow_html=True)
        show_library(user)
    with right:
        if recs:
            show_recs(recs_table(recs, library, answers, played), f"Top 10 · {MODEL_LABELS[model]}")
        else:
            st.info("Mô hình này không có gợi ý nào cho người chơi này.")
        st.caption("Danh sách lấy đúng từ lần chấm test: mô hình học trên 80% thư viện, 20% còn lại được giấu đi "
                   "làm đáp án. Viền xanh lá là game nằm trong phần bị giấu.")


def page_new_user():
    data = load_data()
    names = data["names"]
    popular = data["owners"].index.tolist()
    liked = st.multiselect("Chọn vài game bạn thích", popular, format_func=lambda g: names.get(g, g),
                           placeholder="Gõ tên game, ví dụ Terraria")
    c1, c2 = st.columns([1, 1.4])
    method = c1.segmented_control("Mô hình gợi ý", ["Item-KNN", "Content-based", "Most Popular"],
                                  default="Item-KNN") or "Item-KNN"
    include_new = c2.toggle("Gợi ý cả game mới chưa ai sở hữu",
                            disabled=method != "Content-based",
                            help="Chỉ Content-based làm được: game ra mắt từ 2017 gần như chưa ai sở hữu "
                                 "nên các mô hình dựa trên người chơi khác không biết chúng.")
    if not liked and method != "Most Popular":
        st.info("Chọn ít nhất một game để nhận gợi ý. Chưa chọn game nào thì chỉ Most Popular gợi ý được.")
        return
    recs = recommend_new_user(method, set(liked), include_new and method == "Content-based")
    if not recs:
        st.warning("Chưa tìm được game phù hợp: các game đã chọn thiếu tag hoặc quá ít người sở hữu. "
                   "Thử thêm game khác hoặc đổi sang Most Popular.")
        return
    knn = load_item_knn() if method == "Item-KNN" else None
    show_recs(recs_table(recs, liked, knn=knn), f"Top 10 · {method}")


def main():
    st.set_page_config(page_title="Gợi ý game Steam – nhóm 4", page_icon="🎮", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    st.markdown('<div class="hero"><h1>SteamLit - Game chơi hôm nay</h1>'
                "<p>Gợi ý 10 game bạn chưa có, dựa trên thư viện và giờ chơi của hơn 62.000 người chơi Steam.</p>"
                "</div>", unsafe_allow_html=True)
    mode = st.sidebar.radio("Chế độ", ["Người chơi có sẵn", "Người chơi mới"],
                            captions=["Xem gợi ý cho người chơi trong dữ liệu",
                                      "Tự chọn game bạn thích"])
    st.sidebar.markdown(
        "Mỗi gợi ý kèm lý do: luật *người có A thường có B*, game giống trong thư viện "
        "và tag trùng với gu của bạn.")
    st.sidebar.caption("IT3190 · nhóm 4 · dữ liệu Steam (UCSD)")
    if mode == "Người chơi có sẵn":
        page_existing_user()
    else:
        page_new_user()


main()
