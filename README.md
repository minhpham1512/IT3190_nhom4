# Hệ gợi ý game Steam dựa trên thư viện và thời gian chơi

Bài tập lớn môn **Nhập môn Học máy và Khai phá dữ liệu (IT3190)**, nhóm 4.
- **Đầu vào**: danh sách game một user sở hữu kèm số phút đã chơi (phản hồi ngầm, implicit feedback).
- **Đầu ra**: top-10 game user chưa có, kèm lý do gợi ý (thể loại, tag, "người có A thường có B").

## 1. Dữ liệu
Nguồn: Steam datasets, phòng lab Julian McAuley (UCSD): https://cseweb.ucsd.edu/~jmcauley/datasets.html#steam_data

Dữ liệu **không có trên git** (quá lớn). Tải 4 file sau, đặt vào `data/raw/`, **không giải nén** (code đọc thẳng file `.gz`):

| File | Kích thước | Link tải |
|---|---|---|
| `australian_users_items.json.gz` | 71 MB | https://mcauleylab.ucsd.edu/public_datasets/data/steam/australian_users_items.json.gz |
| `australian_user_reviews.json.gz` | 6,7 MB | https://mcauleylab.ucsd.edu/public_datasets/data/steam/australian_user_reviews.json.gz |
| `steam_games.json.gz` | 2,7 MB | https://mcauleylab.ucsd.edu/public_datasets/data/steam/steam_games.json.gz |
| `bundle_data.json.gz` | 92 KB | https://mcauleylab.ucsd.edu/public_datasets/data/steam/bundle_data.json.gz |

Hoặc tải cả 4 file bằng PowerShell (chạy ở thư mục gốc repo):
```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
$base = "https://mcauleylab.ucsd.edu/public_datasets/data/steam"
foreach ($f in "australian_users_items.json.gz", "australian_user_reviews.json.gz", "steam_games.json.gz", "bundle_data.json.gz") {
    Invoke-WebRequest "$base/$f" -OutFile "data\raw\$f"
}
```
- `steam_reviews.json.gz` (1,3 GB) chỉ dùng cho phần mở rộng, **chưa cần tải**.

## 2. Cài đặt (Windows, PowerShell)
Yêu cầu: Python 3.11+, chạy trên CPU (không cần GPU).
```powershell
git clone https://github.com/minhpham1512/IT3190_nhom4.git
cd IT3190_nhom4
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```
- Trong VS Code: chọn interpreter là `.venv` (Ctrl+Shift+P → *Python: Select Interpreter*).

## 3. Cách chạy
Luôn chạy **từ thư mục gốc repo** bằng `python -m src.<tên_file>`:
```powershell
python -m src.io            # đọc 4 file thô → 7 bảng Parquet trong data/interim/ (~3 phút)
python -m src.io items      # chỉ chạy một phần: items | reviews | games
python -m src.check_keys    # đo tỉ lệ khớp khóa giữa các bảng
python -m src.eda_overview  # tổng quan và độ thưa ma trận user × game
python -m src.preprocess    # GĐ3: làm sạch, lọc k-core, ma trận tag, chia train/val/test → data/processed/
python -m src.models.baseline  # GĐ4: chấm Random / Most Popular / Most Played trên test → reports/baseline_results.csv
# GĐ5: các mô hình gợi ý (fit trên train + val, chấm test) → reports/<tên>_results.csv
python -m src.models.user_knn
python -m src.models.item_knn
python -m src.models.content_based
python -m src.models.association_rules    # luật đầy đủ → data/processed/, top 50 luật → reports/association_rules_top50.csv
python -m src.models.kmeans               # cụm của từng user → data/processed/kmeans_user_clusters.parquet
# GĐ5: baseline fit trên train + val như các mô hình trên → reports/baseline_results_final.csv
python -m src.models.baseline --fit-on train_val
# GĐ5: Hybrid Weighted Score Fusion (chọn trọng số trên val, chấm test một lần)
python -m src.models.hybrid_score
# GĐ5: gộp kết quả và vẽ biểu đồ so sánh → reports/final_comparison*.csv, reports/figures/
python -m src.compare_results
python -m src.plot_results
# GĐ6: Tạo dữ liệu huấn luyện cho Reranker
python -m src.models.reranking.build_dataset
python -m src.models.reranking.features # Trích xuất đặc trưng
python -m src.models.reranking.train_models # Huấn luyện các mô hình Reranking
python -m src.models.reranking.build_validation_dataset # Tạo candidate pool và feature cho Validation
python -m src.models.reranking.evaluate_models # Đánh giá các mô hình Reranking trên Validation
python -m src.models.reranking.test_models     # Chấm reranker tốt nhất trên test một lần → reports/reranking_results.csv
# Bảng so sánh cuối và hình (chạy lại sau khi mọi mô hình xong)
python -m src.compare_results   # → reports/final_comparison.csv
python -m src.plot_results      # → reports/figures/all_*.png, played_*.png
python -m src.plot_tuning       # → reports/figures/s41_*.png, s43_ndcg_vs_coverage.png
# GĐ7: phân tích từ top-10 test đã lưu (không fit lại mô hình)
python -m src.analysis          # tất cả; hoặc: groups | popularity | examples | importance
```
- Mỗi mô hình khi chấm test lưu top-10 của mọi user vào `data/processed/test_recs/<mô hình>.parquet`;
  `src.analysis` (GĐ7) và demo đọc lại các file này nên phải chạy mô hình trước.

### Demo (GĐ8)
```powershell
streamlit run app/streamlit_app.py
```
- **User có sẵn**: chọn user theo nhóm số game, xem thư viện và top-10 của từng mô hình (đúng danh sách đã chấm test), game trúng đáp án được đánh dấu ✓ / ▶.
- **User mới**: tự chọn vài game → Item-KNN, Content-based hoặc Most Popular; bật "game mới" để content-based gợi ý cả game chưa ai sở hữu (item cold start).
- Mỗi gợi ý kèm lý do: luật "người có A thường có B", game giống trong thư viện (Item-KNN), tag trùng.
- Không bấm nút ▶ trên file trong `src/`: Python sẽ tìm module từ thư mục `src/` và báo lỗi `No module named 'src'`.
- Các bảng trong `data/interim/` được mô tả từng cột ở [docs/data_dictionary.md](docs/data_dictionary.md).
- Thứ tự bắt buộc: `src.io` → `src.preprocess` → `src.models.baseline`; mô hình và đánh giá chỉ đọc từ `data/processed/`.
- Biểu đồ EDA nằm trong `notebooks/02_eda.ipynb`, hình lưu ở `reports/figures/`.

Kết quả của `src.preprocess` trong `data/processed/`:

| File | Nội dung |
|---|---|
| `games_clean.parquet` | 32.132 game: `price` dạng số, cờ `is_free`, `price_missing` |
| `reviews_clean.parquet` | 58.431 review: `posted_date`, `year_imputed`, `helpful_yes/total/ratio` |
| `user_items_clean.parquet` | 5.094.082 cặp (user, game) đã bỏ trùng và bỏ app không phải game |
| `user_items_core.parquet` | Lọc k-core (k = 5): 4.926.719 cặp, 62.071 user, 9.162 game |
| `game_tags.npz` + `_rows`/`_cols.parquet` | Ma trận multi-hot game × tag (CSR) kèm ánh xạ dòng/cột |
| `train/val/test.parquet` | Chia ngẫu nhiên trong từng user 70/10/20 (seed 42), cột `score = 1 + log1p(phút)` |

Kết quả của GĐ6 được lưu tại:
- models/reranking/: các mô hình đã huấn luyện.
- data/processed/reranking_train/: dữ liệu candidate huấn luyện.
- data/processed/reranking_validation/: candidate Validation.
- data/processed/reranking_validation_features/: đặc trưng Validation.
- reports/reranking/: kết quả huấn luyện và đánh giá.

## 4. Cấu trúc thư mục
```
IT3190_nhom4/
├── data/
│   ├── raw/                              # Dữ liệu gốc .gz
│   ├── interim/                          # Dữ liệu Parquet sau khi đọc
│   └── processed/                        # Dữ liệu đã làm sạch và chia tập
│       ├── test_recs/                     # Top-10 test của từng mô hình (GĐ7, demo)
│       ├── reranking_train/               # Candidate huấn luyện Reranker
│       ├── reranking_validation/          # Candidate Validation
│       └── reranking_validation_features/ # Features Validation
│
├── src/
│   ├── io.py
│   ├── check_keys.py
│   ├── eda_overview.py
│   ├── preprocess.py
│   ├── split.py
│   ├── metrics.py
│   ├── evaluate.py
│   ├── tuning.py                        # tinh chỉnh trên val, chấm test, lưu top-10 test
│   ├── compare_results.py               # gộp kết quả các mô hình thành bảng so sánh
│   ├── plot_results.py                  # vẽ biểu đồ so sánh
│   ├── plot_tuning.py                   # vẽ đường tinh chỉnh trên val (s41)
│   ├── analysis.py                      # GĐ7: theo nhóm user, thiên lệch phổ biến, ví dụ, feature importance
│   └── models/
│       ├── baseline.py                   # Random / Most Popular / Most Played (--fit-on train | train_val)
│       ├── user_knn.py
│       ├── item_knn.py
│       ├── content_based.py
│       ├── association_rules.py
│       ├── kmeans.py
│       ├── hybrid_score.py
│       └── reranking/
│           ├── build_dataset.py
│           ├── features.py
│           ├── train_models.py
│           ├── build_validation_dataset.py
│           ├── evaluate_models.py
│           └── test_models.py
│
├── models/
│   └── reranking/                        # Các mô hình Reranking đã huấn luyện
│
├── reports/
│   ├── figures/                          # Biểu đồ EDA và kết quả đánh giá
│   └── reranking/                        # Kết quả huấn luyện và đánh giá Reranker
│
├── notebooks/                            # Notebook khám phá dữ liệu
├── app/
│   └── streamlit_app.py                  # Demo Streamlit (GĐ8)
├── docs/                                 # Tài liệu và từ điển dữ liệu
├── requirements.txt
├── .gitignore
└── README.md
```
Lưu ý:
- data/raw/, data/interim/, data/processed/ chứa dữ liệu và các file trung gian, không commit dữ liệu lớn lên Git.
- models/reranking/ chứa các mô hình đã huấn luyện.
- reports/ lưu kết quả đánh giá, bảng CSV và biểu đồ phục vụ báo cáo.
- Các thư mục có thể chứa thêm file hoặc thư mục con ngoài danh sách minh họa trên.
## 5. Phân vai
| Vai | Phụ trách | Giai đoạn |
|---|---|---|
| Minh | Đọc dữ liệu, làm sạch | GĐ1, GĐ3 |
| Minh | Phân tích khám phá (EDA) | GĐ2 |
| Duy | Chia train/test, hàm đánh giá, baseline | GĐ3 (split), GĐ4 |
| Thành | Mô hình: KNN, content-based, luật kết hợp, K-means | GĐ5 |
| E | Xếp hạng lại bằng học máy, demo | GĐ6, GĐ8 |

## 6. Lộ trình và tiến độ
- [x] **GĐ0** Chuẩn bị: đề tài, repo, môi trường, phân vai, dữ liệu, đọc bài báo (s01–s06)
- [x] **GĐ1** Đọc dữ liệu thô, lưu Parquet, từ điển dữ liệu, tỉ lệ khớp khóa (s07–s11)
- [x] **GĐ2** EDA: độ thưa, long-tail, phân bố giờ chơi, top game, thể loại/giá/năm (s12–s17)
- [x] **GĐ3** Làm sạch, lọc k-core, điểm tương tác từ giờ chơi, chia train/val/test (s18–s24)
- [x] **GĐ4** Hàm đánh giá (Precision/Recall/NDCG/HitRate@K, Coverage) và baseline Random / Most Popular / Most Played (s25–s27)
- [x] **GĐ5** Mô hình gợi ý: Item-KNN, User-KNN, content-based, luật kết hợp, K-means, hybrid (s28–s34)
- [x] **GĐ6** Xếp hạng lại bằng Random Forest, MLP, Naive Bayes (s35–s39)
- [x] **GĐ7** Đánh giá và so sánh: theo nhóm user, thiên lệch phổ biến, ví dụ định tính, feature importance (s40–s44)
- [x] **GĐ8** Demo Streamlit (s45–s48)
- [ ] **GĐ9** Báo cáo và slide (s49–s54)
- [ ] **GĐ10** Mở rộng (s55–s56)

## 7. Quy ước chung
- `random_state=42` ở mọi chỗ có ngẫu nhiên.
- Mọi thứ "học" từ dữ liệu (chuẩn hóa, TF-IDF, độ phổ biến, luật, cụm) **chỉ fit trên tập train** để tránh rò rỉ dữ liệu.
- Mọi mô hình chấm trên **cùng tập test, cùng thước đo** với baseline.
- Ma trận user × game lưu dạng thưa (`scipy.sparse`).
- Đường dẫn trong code dùng `pathlib`; biểu đồ lưu vào `reports/figures/` với tên rõ nghĩa.
- Thêm thư viện: ghi vào `requirements.txt` (ghim phiên bản) và `docs/references.md`.
- Không commit dữ liệu; commit nhỏ, thông điệp tiếng Việt rõ ràng.
