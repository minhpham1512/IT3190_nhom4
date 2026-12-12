# Ảnh chụp demo (GĐ8, s48)

Demo: `streamlit run app/streamlit_app.py`. Ảnh chụp ở độ rộng 1440 px (ảnh 08: 420 px, giao diện điện thoại).

| Ảnh | Tính năng |
|---|---|
| `01_nguoi_choi_co_san_reranker.png` | Người chơi có sẵn (nhóm 51–200 game): thư viện kèm thanh giờ chơi, bảng điểm (3/10 gợi ý trúng), top-10 của Reranker; viền xanh lá = game nằm trong 20% thư viện bị giấu làm đáp án |
| `02_luat_ket_hop_ly_do.png` | Cùng người chơi, mô hình Luật kết hợp (4/10 trúng): lý do "Người có A thường có game này (độ tin cậy x%)" |
| `03_most_popular_so_sanh.png` | Cùng người chơi, Most Popular (0/10 trúng) để so sánh với các mô hình trên |
| `04_dang_bang.png` | Chế độ xem dạng bảng: thể loại, giá, năm, số người sở hữu, lý do |
| `05_nguoi_choi_moi_trong.png` | Người chơi mới chưa chọn game: hướng dẫn chọn game (cold start) |
| `06_nguoi_choi_moi_item_knn.png` | Người chơi mới chọn Terraria, Portal 2, Left 4 Dead 2 → Item-KNN, lý do "Cùng nhóm người chơi với …" |
| `07_content_based_game_moi.png` | Content-based bật "gợi ý cả game mới chưa ai sở hữu": có game 2017 chưa ai sở hữu (White Noise 2) → item cold start |
| `08_giao_dien_dien_thoai.png` | Giao diện trên màn hình hẹp (điện thoại) |

Ảnh 09–15: cùng người chơi `76561198072815531` (107 game mô hình được biết, 27 game bị giấu), lần lượt từng mô hình còn lại — đủ cả 10 mô hình trong demo:

| Ảnh | Mô hình | Gợi ý trúng |
|---|---|---|
| `01_nguoi_choi_co_san_reranker.png` | Reranker (Random Forest) | 3/10 |
| `02_luat_ket_hop_ly_do.png` | Luật kết hợp | 4/10 |
| `09_hybrid.png` | Hybrid (User + Item + Content) | 1/10 |
| `10_user_knn.png` | User-KNN | 1/10 |
| `11_item_knn.png` | Item-KNN | 0/10 |
| `12_kmeans.png` | K-means | 1/10 |
| `13_content_based.png` | Content-based | 1/10 |
| `03_most_popular_so_sanh.png` | Most Popular | 0/10 |
| `14_most_played.png` | Most Played | 0/10 |
| `15_random.png` | Random | 0/10 |

Đây chỉ là một người chơi minh hoạ; kết quả trung bình trên toàn bộ tập test xem `reports/final_comparison.csv`.

Ảnh bìa game lấy từ CDN công khai của Steam theo mã game; game không có ảnh hiện nền thay thế.
