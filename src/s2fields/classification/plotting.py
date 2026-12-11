"""발표용 그림 스크립트(scripts/plots)가 공유하는 도우미. matplotlib 필요."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import END, OUT, START, STEP, setup_plot

CROP_ORDER = ["벼", "콩", "배추", "마늘", "양파"]
CROP_COLORS = {"벼": "#e9c46a", "콩": "#e76f51", "배추": "#2a9d8f", "마늘": "#8d6bb8", "양파": "#4a7bd0"}


def setup(font_size: int | None = 12) -> None:
    """출력 폴더·Agg 백엔드·한글 폰트를 준비하고 기본 글자 크기를 정한다 (None 이면 matplotlib 기본값)."""
    import matplotlib.pyplot as plt
    setup_plot()
    if font_size is not None:
        plt.rcParams["font.size"] = font_size


def bin_edges() -> pd.DatetimeIndex:
    """feature 와 같은 15일 구간 경계 (START ~ END, STEP 일 간격)."""
    return pd.date_range(START, END, freq=f"{STEP}D")


def clean_axes(*axes) -> None:
    """위·오른쪽 테두리 제거. Axes 또는 Axes 배열을 받는다."""
    for ax in np.ravel(axes):
        ax.spines[["top", "right"]].set_visible(False)


def save(fig, name: str, dpi: int = 150, **kw):
    """fig 를 OUT/name 으로 저장하고 경로를 반환한다."""
    path = OUT / name
    fig.savefig(path, dpi=dpi, **kw)
    return path
