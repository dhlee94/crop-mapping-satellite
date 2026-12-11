"""2단계 오답 원인 분석 (LLM 호출 없음, 비용 없음).

여러 실행(같은 필지, 같은 2단계 변형)의 결과 CSV 와 그 1단계 JSON 을 필지 단위로 모아서
  - 필지별 오답률 (반복해도 틀리는 필지 = 일관된 오답, 가끔 틀리는 필지 = 호출 간 변동)
  - 오답 유형: 'no_window' (정답 구간에 최성기가 드는 시즌이 아예 없음 = 시즌 분할/추출 문제)
               'wrong_crop' (그 시즌의 작물을 잘못 고름)
  - 틀린 답의 확신도, 틀린 작물 분포
를 계산한다. 정답 구간(WINDOW)은 evaluation.common 의 가정을 따른다.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from ..evaluation.common import WINDOW


def _window_idx(seasons: list[dict], truth: str) -> int | None:
    lo, hi = (pd.Timestamp(x) for x in WINDOW[truth])
    for i, s in enumerate(seasons):
        if s.get("mos") and lo <= pd.Timestamp(s["mos"]) <= hi:
            return i
    return None


def collect_runs(runs: dict[str, tuple[str | Path, str | Path]], variant: str = "D") -> pd.DataFrame:
    """runs = {이름: (2단계 결과 CSV, 그 1단계 JSON)} -> 행 = (실행, 필지) 표.
    열: run, field, truth, pred(정답 구간 시즌의 예측), prob, ok, kind(ok | no_window | wrong_crop),
        n_seasons, win_sos, win_mos, win_eos, all_preds(시즌별 예측)."""
    rows = []
    for name, (csv, s1) in runs.items():
        res = json.loads(Path(s1).read_text(encoding="utf-8"))["results"]
        df = pd.read_csv(csv, encoding="utf-8-sig")
        df = df[df["variant"] == variant]
        for _, r in df.iterrows():
            seasons = res[r["field"]]["seasons"]
            parts = [re.match(r"(.+)\((\d+)\)", p).groups() for p in str(r["per_season"]).split("|")] if pd.notna(r.get("per_season")) else []
            wi = _window_idx(seasons, r["truth"])
            pred = prob = None
            if wi is not None and wi < len(parts):
                pred, prob = parts[wi][0], int(parts[wi][1])
            ok = pred == r["truth"]
            ws = seasons[wi] if wi is not None else {}
            rows.append(dict(run=name, field=r["field"], truth=r["truth"], pred=pred, prob=prob, ok=ok,
                             kind="ok" if ok else ("no_window" if wi is None else "wrong_crop"),
                             n_seasons=len(seasons), win_sos=ws.get("sos"), win_mos=ws.get("mos"), win_eos=ws.get("eos"),
                             all_preds="/".join(p[0] for p in parts)))
    return pd.DataFrame(rows)


def field_table(runs_df: pd.DataFrame) -> pd.DataFrame:
    """필지별: 실행 수, 오답 횟수, 오답 유형별 횟수, 가장 흔한 오답 작물, 맞았을 때/틀렸을 때 평균 확신도."""
    out = []
    for (truth, field), g in runs_df.groupby(["truth", "field"], sort=False):
        wrong = g[~g.ok]
        out.append(dict(truth=truth, field=field.split(":")[1], runs=len(g), wrong=len(wrong),
                        no_window=int((g.kind == "no_window").sum()), wrong_crop=int((g.kind == "wrong_crop").sum()),
                        top_wrong=wrong.pred.fillna("(시즌 없음)").value_counts().index[0] if len(wrong) else "",
                        prob_ok=round(g[g.ok].prob.mean(), 0) if g.ok.any() else None,
                        prob_wrong=round(wrong.prob.mean(), 0) if wrong.prob.notna().any() else None))
    return pd.DataFrame(out)


def confidence_table(runs_df: pd.DataFrame, bins=(0, 59, 69, 79, 89, 100)) -> pd.DataFrame:
    """확신도 구간별 (답한 건수, 정답률). 시즌 없음(확신도 없음)은 제외."""
    d = runs_df[runs_df.prob.notna()].copy()
    d["확신도"] = pd.cut(d.prob, list(bins), include_lowest=True)
    return d.groupby("확신도", observed=True).ok.agg(n="size", correct="sum").assign(acc=lambda t: (t.correct / t.n).round(2))
