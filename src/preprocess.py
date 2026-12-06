import pandas as pd
import numpy as np

from src.split import split_all
from pathlib import Path
from src.io import INTERIM_DIR, ROOT

PROCESSED_DIR = ROOT / "data" / "processed"


def kcore(df: pd.DataFrame, k_user: int = 10, k_item: int = 5) -> pd.DataFrame:
    """Lọc lặp tới khi mọi user có >= k_user game và mọi game có >= k_item user.

    Input:  df - bảng có cột user_id, item_id (đã bỏ cặp 0 phút)
    Output: bảng đã lọc, index đánh lại từ 0
    """
    while True:
        n_before = len(df)
        item_cnt = df.groupby("item_id", observed=True)["user_id"].transform("size")
        df = df[item_cnt >= k_item]
        user_cnt = df.groupby("user_id", observed=True)["item_id"].transform("size")
        df = df[user_cnt >= k_user]
        if len(df) == n_before:
            break
    return df.reset_index(drop=True)


def build_signal(user_items: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Tách bảng sở hữu và bảng tín hiệu từ user_items.

    Input:  user_items - cột user_id, item_id, playtime_forever (phút)
    Output: (owned, signal)
            owned:  user_id, item_id, mọi cặp sở hữu kể cả 0 phút
                    (chỉ dùng để loại game đã có khi gợi ý)
            signal: user_id, item_id, score, chỉ cặp playtime_forever > 0,
                    score = log1p(playtime_forever)
    """
    df = user_items.drop_duplicates(subset=["user_id", "item_id"], ignore_index=True)
    owned = df[["user_id", "item_id"]]
    signal = df[df["playtime_forever"] > 0]
    signal = signal[["user_id", "item_id"]].assign(score=np.log1p(df["playtime_forever"]))
    return owned, signal

def filter_owned(owned: pd.DataFrame, core: pd.DataFrame) -> pd.DataFrame:
    """Giữ các cặp sở hữu có user và game đều còn sau k-core.

    Output: bảng owned đã lọc, index đánh lại từ 0.
    Ghi chú: cặp 0 phút của user/game còn lại VẪN phải giữ.
    """
    users = set(core["user_id"])
    items = set(core["item_id"])
    mask = owned["user_id"].isin(users) & owned["item_id"].isin(items)


def main() -> None:
    user_items = pd.read_parquet(INTERIM_DIR / "user_items.parquet")
    owned, signal = build_signal(user_items)
    core = kcore(signal, k_user=10, k_item=5)
    owned = filter_owned(owned, core)
    train, val, test = split_all(core)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    tables = {
        "owned": owned,
        "train": train,
        "val": val,
        "test": test,
    }
    print(f"signal: {len(signal):,} dòng | sau k-core: {len(core):,} dòng")
    print(f"user còn lại: {core['user_id'].nunique():,} | game còn lại: {core['item_id'].nunique():,}")
    print(f"owned: {len(owned):,} | train: {len(train):,} | val: {len(val):,} | test: {len(test):,}")
    print("tổng train+val+test == core:", len(train) + len(val) + len(test) == len(core))
    for name, df in tables.items():
        df.to_parquet(PROCESSED_DIR / f"{name}.parquet", index=False)

    keys = ["user_id", "item_id"]
    train, val, test = (
        t.merge(core, on=keys, how="left", validate="one_to_one")
        for t in (train, val, test))

    if __name__ == "__main__":
        main()