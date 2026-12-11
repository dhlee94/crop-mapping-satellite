"""API/데이터 없이 시험용으로 쓰는 더미 시계열."""
from __future__ import annotations

import numpy as np
import pandas as pd


def dummy_obs(year: int = 2026, seed: int = 0) -> dict[str, pd.DataFrame]:
    """콩 모양(6월 상승, 8월말 정점, 10월 하락) 가우시안 곡선 + 노이즈/결측. load_obs() 와 같은 형식."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(f"{year}-05-01", f"{year}-11-10", freq="3D")
    t = (days - pd.Timestamp(f"{year}-01-01")).days.to_numpy()
    base = 0.2 + 0.65 * np.exp(-((t - 240) / 45.0) ** 2)
    obs = {}
    for role, shift in (("sos", 0.0), ("peak", 0.02), ("eos", 0.02)):
        v = base + shift + rng.normal(0, 0.03, len(t))
        v[rng.random(len(t)) < 0.15] = np.nan          # 결측
        v[rng.random(len(t)) < 0.05] -= 0.3            # 구름 노이즈
        obs[role] = pd.DataFrame({"field_id": "더미_콩:dummy_1", "date": days, "value": v}).dropna()
    return obs
