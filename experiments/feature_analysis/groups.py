"""feature 이름을 (통계, 지수, 구간, 계절) 로 풀어 묶음 중요도 계산에 쓴다."""
from __future__ import annotations

import pandas as pd

from data import bin_start

SEASON_OF_MONTH = {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
                   6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}
SEASON_ORDER = ["가을", "겨울", "봄", "여름"]
STAT_ORDER = ["대표값", "std", "q25", "q75"]


def parse(name: str) -> dict:
    stat = "대표값"
    for p in ("std", "q25", "q75"):
        if name.startswith(p + "_"):
            stat, name = p, name[len(p) + 1:]
    idx, b = name.rsplit("_b", 1)
    b = int(b)
    mid = bin_start(b) + pd.Timedelta(days=7)               # 구간 가운데 날짜로 계절 판정
    return dict(stat=stat, index=idx, bin=b, month=mid.month, season=SEASON_OF_MONTH[mid.month],
                bin_label=f"{bin_start(b):%y-%m-%d}")


def group_table(columns) -> pd.DataFrame:
    return pd.DataFrame([parse(c) for c in columns], index=list(columns))


def aggregate(importance: pd.Series, by: str, table: pd.DataFrame | None = None) -> pd.Series:
    """feature 별 중요도 -> 묶음별 합계 (SHAP 은 가법적이라 합계가 의미 있다)."""
    t = table if table is not None else group_table(importance.index)
    return importance.groupby(t.loc[importance.index, by]).sum().sort_values(ascending=False)
