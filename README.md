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
```
- Không bấm nút ▶ trên file trong `src/`: Python sẽ tìm module từ thư mục `src/` và báo lỗi `No module named 'src'`.
- Các bảng trong `data/interim/` được mô tả từng cột ở [docs/data_dictionary.md](docs/data_dictionary.md).

## 4. Cấu trúc thư mục
```
data/raw/            file gốc .gz (tự tải, không lên git)
data/interim/        bảng Parquet mới đọc, chưa làm sạch
data/processed/      dữ liệu đã làm sạch, sẵn sàng cho mô hình
notebooks/           notebook khám phá, đánh số 01_, 02_…
src/                 code dùng lại: io.py, check_keys.py, (sau này) preprocess.py, split.py, metrics.py, models/
app/                 demo Streamlit
reports/figures/     biểu đồ cho báo cáo và slide
docs/                từ điển dữ liệu, ghi chú bài báo, tài liệu tham khảo
```

## 5. Phân vai
| Vai | Phụ trách | Giai đoạn |
|---|---|---|
| A | Đọc dữ liệu, làm sạch | GĐ1, GĐ3 |
| B | Phân tích khám phá (EDA) | GĐ2 |
| C | Chia train/test, hàm đánh giá, baseline | GĐ3 (split), GĐ4 |
| D | Mô hình: KNN, content-based, luật kết hợp, K-means | GĐ5 |
| E | Xếp hạng lại bằng học máy, demo | GĐ6, GĐ8 |

## 6. Lộ trình và tiến độ
- [x] **GĐ0** Chuẩn bị: đề tài, repo, môi trường, phân vai, dữ liệu, đọc bài báo (s01–s06)
- [x] **GĐ1** Đọc dữ liệu thô, lưu Parquet, từ điển dữ liệu, tỉ lệ khớp khóa (s07–s11)
- [ ] **GĐ2** EDA: độ thưa, long-tail, phân bố giờ chơi, top game, thể loại/giá/năm (s12–s17)
- [ ] **GĐ3** Làm sạch, lọc k-core, điểm tương tác từ giờ chơi, chia train/val/test (s18–s24)
- [ ] **GĐ4** Hàm đánh giá (Precision/Recall/NDCG/HitRate@K, Coverage) và baseline (s25–s27)
- [ ] **GĐ5** Mô hình gợi ý: Item-KNN, User-KNN, content-based, luật kết hợp, K-means, hybrid (s28–s34)
- [ ] **GĐ6** Xếp hạng lại bằng Random Forest, MLP, Naive Bayes (s35–s39)
- [ ] **GĐ7** Đánh giá và so sánh (s40–s44)
- [ ] **GĐ8** Demo Streamlit (s45–s48)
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
