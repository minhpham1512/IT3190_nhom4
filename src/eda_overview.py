"""s12: tổng quan và độ thưa (sparsity) của ma trận user × game."""
import numpy as np
import pandas as pd
from scipy import sparse

from src.io import INTERIM_DIR


def load_interactions() -> pd.DataFrame:
    """Đọc user_items.parquet, bỏ cặp (user_id, item_id) bị lặp.

    Output: DataFrame cột user_id, item_id, playtime_forever, playtime_2weeks
    Ghi chú: 684 user bị lặp ở file gốc → có thể sinh cặp trùng; s21 sẽ xử lý kỹ hơn.
    """
    df = pd.read_parquet(INTERIM_DIR / "user_items.parquet")
    n_before = len(df)
    df = df.drop_duplicates(subset=["user_id", "item_id"], ignore_index=True)
    print(f"bỏ {n_before - len(df):,} dòng trùng cặp (user, game), còn {len(df):,}")
    # category vẫn nhớ giá trị không còn dòng nào → bỏ để .cat.codes liên tục 0..n-1
    for col in ["user_id", "item_id"]:
        df[col] = df[col].cat.remove_unused_categories()
    return df


def overview_stats(df: pd.DataFrame) -> dict:
    """Các con số tổng quan.

    Output: dict gồm n_users, n_items, nnz, density, sparsity,
            avg_items_per_user, avg_users_per_item
    """
    n_users = df["user_id"].nunique()
    n_items = df["item_id"].nunique()
    nnz = len(df)
    density = nnz / (n_users * n_items)
    return {
        "n_users": n_users,
        "n_items": n_items,
        "nnz": nnz,
        "density": f"{density:.4%}",
        "sparsity": f"{1 - density:.4%}",
        "avg_items_per_user": round(nnz / n_users, 1),
        "avg_users_per_item": round(nnz / n_items, 1),
    }


def build_matrix(df: pd.DataFrame) -> tuple[sparse.csr_matrix, pd.Index, pd.Index]:
    """Dựng ma trận CSR user × game, giá trị 1 = có sở hữu.

    Output: (R, users, items) với R[u, i] = 1, users[u] / items[i] là id tương ứng
    """
    rows = df["user_id"].cat.codes.to_numpy()
    cols = df["item_id"].cat.codes.to_numpy()
    data = np.ones(len(df), dtype=np.float32)
    users = df["user_id"].cat.categories
    items = df["item_id"].cat.categories
    R = sparse.csr_matrix((data, (rows, cols)), shape=(len(users), len(items)))
    return R, users, items


def memory_report(R: sparse.csr_matrix) -> None:
    """In bộ nhớ thực tế của R (thưa) so với nếu lưu đặc float64."""
    sparse_bytes = R.data.nbytes + R.indices.nbytes + R.indptr.nbytes
    dense_bytes = R.shape[0] * R.shape[1] * 8
    print(f"thưa (CSR): {sparse_bytes / 1e6:.1f} MB "
          f"(data {R.data.nbytes / 1e6:.1f} + indices {R.indices.nbytes / 1e6:.1f} + indptr {R.indptr.nbytes / 1e6:.1f})")
    print(f"đặc float64: {dense_bytes / 1e9:.2f} GB → gấp {dense_bytes / sparse_bytes:.0f} lần")


def main() -> None:
    df = load_interactions()
    stats = overview_stats(df)
    for k, v in stats.items():
        print(f"{k:20s} {v}")
    R, users, items = build_matrix(df)
    print("kích thước R:", R.shape, "| nnz:", R.nnz)
    memory_report(R)

    # kiểm tra: tổng mỗi hàng của R = số game của user đó
    per_user = np.asarray(R.sum(axis=1)).ravel()
    assert per_user.sum() == len(df)
    print(f"số game/user: trung vị {np.median(per_user):.0f}, lớn nhất {per_user.max():.0f}")


if __name__ == "__main__":
    main()
