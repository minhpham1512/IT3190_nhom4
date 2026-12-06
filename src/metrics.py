"""s25: các thước đo đánh giá gợi ý top-K."""
import math


def _n_hits(recommended: list, relevant: set, k: int) -> int:
    """Số game trong top-k nằm trong tập test (giả định recommended không có id trùng)."""
    return sum(1 for item in recommended[:k] if item in relevant)


def precision_at_k(recommended: list, relevant: set, k: int) -> float:
    """Tỉ lệ game trong top-k nằm trong tập test của user.

    Input:  recommended - list id game, đã xếp hạng
            relevant    - set id game test của user
            k           - độ dài danh sách
    Output: float trong [0, 1]
    """
    if k <= 0:
        return 0.0
    return _n_hits(recommended, relevant, k) / k


def recall_at_k(recommended: list, relevant: set, k: int) -> float:
    """Tỉ lệ game test của user được tìm thấy trong top-k.

    Input:  recommended - list id game, đã xếp hạng
            relevant    - set id game test của user
            k           - độ dài danh sách
    Output: float trong [0, 1]; nếu relevant rỗng thì trả về 0.0
    """
    if k <= 0 or not relevant:
        return 0.0
    return _n_hits(recommended, relevant, k) / len(relevant)


def ndcg_at_k(recommended: list, relevant: set, k: int) -> float:
    """NDCG@k với nhãn nhị phân (game test = 1, còn lại = 0).

    Input:  recommended - list id game, đã xếp hạng
            relevant    - set id game test của user
            k           - độ dài danh sách
    Output: float trong [0, 1]; nếu relevant rỗng hoặc k <= 0 thì 0.0
    """
    if k <= 0 or not relevant:
        return 0.0
    dcg = 0.0
    for rank, item in enumerate(recommended[:k], start=1):
        if item in relevant:
            dcg += 1 / math.log2(rank + 1)
    n_ideal = min(len(relevant), k)
    idcg = sum(1 / math.log2(rank + 1) for rank in range(1, n_ideal + 1))
    return dcg / idcg


def hit_rate_at_k(recommended: list, relevant: set, k: int) -> float:
    """1.0 nếu top-k có ít nhất một game test, ngược lại 0.0.

    Ghi chú: hàm này chấm cho MỘT user; trung bình trên mọi user làm ở nơi gọi.
    """
    if k <= 0 or not relevant:
        return 0.0
    return 1.0 if _n_hits(recommended, relevant, k) > 0 else 0.0


def catalog_coverage(all_recommended: list[list], n_items: int, k: int) -> float:
    """Tỉ lệ game trong catalog xuất hiện ít nhất một lần trong top-k của mọi user.

    Input:  all_recommended - list gồm danh sách gợi ý của từng user
            n_items         - tổng số game trong catalog (sau k-core)
            k               - độ dài danh sách
    Output: float trong [0, 1]
    """
    if k <= 0 or n_items <= 0:
        return 0.0
    seen_items = set()
    for recs in all_recommended:
        seen_items.update(recs[:k])
    return len(seen_items) / n_items
