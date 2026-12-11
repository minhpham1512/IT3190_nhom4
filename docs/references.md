# Tài liệu tham khảo
Ghi lại mọi dữ liệu, bài báo, thư viện và mã nguồn tái sử dụng ngay khi bắt đầu dùng (yêu cầu của môn).
`requirements.txt` cho máy cài đặt; file này cho người đọc: dùng **ở đâu**, **để làm gì**, **nguồn**.

## Dữ liệu
- Steam datasets, phòng lab Julian McAuley (UCSD): https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data
  - Dùng 4 file: `australian_users_items`, `australian_user_reviews`, `steam_games`, `bundle_data` (chi tiết ở `README.md`, `docs/data_dictionary.md`).

## Bài báo
- 3 bài báo gốc của bộ dữ liệu: xem ghi chú trong [papers.md](papers.md).

## Thư viện Python
| Thư viện | Phiên bản | Dùng ở đâu | Để làm gì |
|---|---|---|---|
| pandas | 3.1.2 | `src/io.py`, `src/check_keys.py`, `src/eda_overview.py`, `src/preprocess.py`, notebook | bảng dữ liệu, explode, groupby, thống kê mô tả |
| pyarrow | 26.0.1 | qua `pandas.read_parquet` / `to_parquet` | đọc/ghi Parquet trong `data/interim/` |
| numpy | 2.5.5 | `src/eda_overview.py`, `src/preprocess.py`, `src/split.py`, notebook | tính toán mảng, bin thang log, `log1p`, xáo ngẫu nhiên `default_rng(42)` |
| scipy | 1.18.1 | `src/eda_overview.py`, `src/preprocess.py` | ma trận thưa `scipy.sparse.csr_matrix` user × game, game × tag (`save_npz`) |
| matplotlib | 3.11.2 | `notebooks/02_eda.ipynb`, `src/plot_results.py`, `src/plot_tuning.py`, `src/analysis.py` | vẽ biểu đồ lưu vào `reports/figures/` (EDA, so sánh mô hình, đường tinh chỉnh trên val s41) |
| ipykernel | 7.4.0 | notebook | chạy notebook bằng Python của `.venv` trong VS Code |
| scikit-learn | 1.9.1 | `src/preprocess.py`, `src/models/`, `src/models/reranking/` | `MultiLabelBinarizer` mã hóa multi-hot genres + tags (s22); `NearestNeighbors(metric="cosine", algorithm="brute")` tìm láng giềng trong `user_knn.py`, `item_knn.py` (L7); `TfidfTransformer` + `normalize` cho vector tag và hồ sơ user trong `content_based.py`; `MiniBatchKMeans` phân cụm user trong `kmeans.py` (L4–5), `silhouette_score` (mẫu 10.000 user) đánh giá chất lượng cụm khi chọn K; `RandomForestClassifier` (L8), `MLPClassifier` + `StandardScaler` trong `Pipeline` (L10), `GaussianNB` (L9) xếp hạng lại trong `reranking/train_models.py`; `permutation_importance` (AUC giảm khi xáo một đặc trưng) đo độ quan trọng đặc trưng reranker trong `src/analysis.py` (GĐ7) |
| mlxtend | 0.25.0 | `src/models/association_rules.py` | `fpgrowth` khai thác tập phổ biến, `association_rules` sinh luật A → B (L12) |
| joblib | 1.6.0 | `src/models/reranking/train_models.py`, `evaluate_models.py`, `src/analysis.py` | lưu/đọc mô hình reranker đã huấn luyện (`models/reranking/*.joblib`); cài kèm scikit-learn |
| seaborn | 0.13.2 | chưa dùng | (dự kiến) biểu đồ thống kê |
| streamlit | 1.67.0 | `app/streamlit_app.py` | demo GĐ8: giao diện chọn user/game, `st.cache_resource` nạp dữ liệu và mô hình một lần |

## Thư viện chuẩn Python
- `gzip`: đọc thẳng file `.gz` không cần giải nén; `ast.literal_eval`: parse từng dòng dạng dict Python (file không phải JSON chuẩn); `pathlib`: đường dẫn không phụ thuộc hệ điều hành; `html.unescape`: đổi `&amp;` → `&` trong genres (s22); `math.log2`: NDCG trong `src/metrics.py`.

## Mã nguồn tái sử dụng / phương pháp ngoài môn
- Chưa có.
