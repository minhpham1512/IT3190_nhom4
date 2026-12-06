"""s24: chia train/val/test theo từng user."""
import numpy as np
import pandas as pd

def split_sizes(n: int, val_frac: float = 0.1, test_frac: float = 0.2) -> tuple[int, int, int]:
    """Số game ở mỗi tập cho một user có n game có tín hiệu.

    Output: (n_train, n_val, n_test), tổng bằng n, val và test mỗi tập >= 1
    """
    if n < 3:
        raise ValueError(f"cần ít nhất 3 game, nhận n={n}")
    n_test = max(1,round(test_frac*n))
    n_val = max(1,round(val_frac*n))
    n_train = n- n_test - n_val
    return n_train, n_val, n_test


def split_user(items: list, rng: np.random.Generator) -> tuple[list, list, list]:
    """Xáo ngẫu nhiên game của một user rồi chia train/val/test.

    Input:  items - list id game có tín hiệu của một user
            rng   - bộ sinh số ngẫu nhiên dùng chung (tạo một lần ở ngoài)
    Output: (train, val, test), ba list không giao nhau, gộp lại đủ items
    """
    n_train, n_val, n_test = split_sizes(len(items))
    shuffled = rng.permutation(items).tolist()
    train = shuffled[:n_train]
    val = shuffled[n_train:n_val+n_train]
    test = shuffled[n_train + n_val:]
    return train, val, test


def split_all(interactions: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia train/val/test cho mọi user.

    Input:  interactions - bảng có cột user_id, item_id (đã bỏ 0 phút, đã k-core)
            seed         - hạt giống ngẫu nhiên (quy ước nhóm: 42)
    Output: (train, val, test), mỗi bảng có cột user_id, item_id
    """
    rng = np.random.default_rng(seed) #const
    rows = {"train": [], "val": [], "test": []}

    for user_id, group in interactions.groupby("user_id", sort=True, observed=True):
        train, val, test = split_user(group["item_id"].tolist(), rng)
        rows["train"] += [(user_id, item) for item in train]
        rows["val"]   += [(user_id, item) for item in val]
        rows["test"]  += [(user_id, item) for item in test]

    cols = ["user_id", "item_id"]
    return (pd.DataFrame(rows["train"], columns=cols),
            pd.DataFrame(rows["val"], columns=cols),
            pd.DataFrame(rows["test"], columns=cols))