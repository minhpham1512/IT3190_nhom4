"""s24: chia train/val/test theo từng user."""
import numpy as np
import pandas as pd


def split_sizes(n: int, val_frac: float = 0.1, test_frac: float = 0.2) -> tuple[int, int, int]:
    """Số game ở mỗi tập cho một user có n game.

    Output: (n_train, n_val, n_test), tổng bằng n, val và test mỗi tập >= 1
    """
    if n < 3:
        raise ValueError(f"cần ít nhất 3 game, nhận n={n}")
    n_test = max(1, round(test_frac * n))
    n_val = max(1, round(val_frac * n))
    n_train = n - n_test - n_val
    return n_train, n_val, n_test


def split_user(items: list, rng: np.random.Generator) -> tuple[list, list, list]:
    """Xáo ngẫu nhiên phần tử của một user rồi chia train/val/test.

    Input:  items - list phần tử của một user (id game, hoặc vị trí dòng trong bảng)
            rng   - bộ sinh số ngẫu nhiên dùng chung (tạo một lần ở ngoài)
    Output: (train, val, test), ba list không giao nhau, gộp lại đủ items
    """
    n_train, n_val, n_test = split_sizes(len(items))
    shuffled = rng.permutation(items).tolist()
    train = shuffled[:n_train]
    val = shuffled[n_train:n_train + n_val]
    test = shuffled[n_train + n_val:]
    return train, val, test


def split_all(interactions: pd.DataFrame, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Chia train/val/test cho mọi user, giữ nguyên mọi cột của bảng.

    Input:  interactions - bảng có cột user_id, item_id và các cột khác (score, ...);
                           đã k-core nên mỗi user có >= 3 dòng
            seed         - hạt giống ngẫu nhiên (quy ước nhóm: 42)
    Output: (train, val, test), cùng cột với interactions, index đánh lại từ 0
    """
    rng = np.random.default_rng(seed)
    parts = {"train": [], "val": [], "test": []}
    # .indices: {user_id: mảng VỊ TRÍ dòng của user}, theo thứ tự user_id → kết quả lặp lại được
    groups = interactions.groupby("user_id", sort=True, observed=True).indices
    for positions in groups.values():
        train, val, test = split_user(positions, rng)
        parts["train"] += train
        parts["val"] += val
        parts["test"] += test
    return tuple(interactions.iloc[parts[name]].reset_index(drop=True)
                 for name in ("train", "val", "test"))
