"""저장된 KMA 원본 parquet 요약: 관측소 수, 연도별 행 수, 컬럼 목록, 컬럼별 결측 비율.

결측 비율은 '진짜 null + 빈 문자열' 만 센다. 원본의 결측 코드(-9.0, -99.0 등)는 값이므로
따로 '결측 코드 의심' 열로 보여줄 뿐 바꾸지 않는다.

    python inspect_raw.py                 # data/raw 요약
    python inspect_raw.py --root data/raw --source asos
    python inspect_raw.py --mock          # API 키 없이: 가짜 데이터를 임시 폴더에 만들어 같은 요약을 출력
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import argparse
import sys
import tempfile
from datetime import date
from pathlib import Path

import pandas as pd

SENTINELS = ("-9", "-9.0", "-99", "-99.0", "-999", "-999.0")


def summarize_stations(root: Path) -> None:
    print("== 관측소 ==")
    for src in ("asos", "aws"):
        p = root / f"stations_{src}.parquet"
        if p.exists():
            df = pd.read_parquet(p)
            print(f"  {src}: {len(df)}개 | 컬럼 {list(df.columns)}")
        else:
            print(f"  {src}: 파일 없음 ({p})")


def summarize_dataset(root: Path, source: str, freq: str) -> None:
    files = sorted((root / source / freq).glob("year=*/data.parquet"))
    if not files:
        return
    print(f"\n== {source}/{freq} ==")
    cols: list[str] = []
    nulls = pd.Series(dtype="float64")
    sent = pd.Series(dtype="float64")
    total = 0
    stations: set[str] = set()
    for f in files:
        df = pd.read_parquet(f)
        year = f.parent.name.split("=")[1]
        stn_col = next((c for c in ("STN", "stn", "stnId", "stn_id", "STN_ID") if c in df.columns), None)
        n_stn = df[stn_col].nunique() if stn_col and len(df) else 0
        if stn_col:
            stations |= set(df[stn_col].dropna().astype(str))
        tm = next((c for c in df.columns if c.lower().startswith(("tm", "yymmdd"))), None)
        span = f"{df[tm].min()} ~ {df[tm].max()}" if tm and len(df) else "-"
        print(f"  {year}: {len(df):>10,}행 | 지점 {n_stn:>4} | {span}")
        for c in df.columns:
            if c not in cols:
                cols.append(c)
        s = df.astype("string")
        nulls = nulls.add((s.isna() | (s.apply(lambda x: x.str.strip()) == "")).sum(), fill_value=0)
        sent = sent.add(s.isin(SENTINELS).sum(), fill_value=0)
        total += len(df)
    print(f"  합계: {total:,}행 | 고유 지점 {len(stations)}")
    print(f"  컬럼 {len(cols)}개")
    w = max(len(c) for c in cols)
    print(f"  {'컬럼'.ljust(w)}  {'결측(null/빈값)':>14}  {'결측코드 의심':>12}")
    for c in cols:
        n = nulls.get(c, 0)
        sc = sent.get(c, 0)
        print(f"  {c.ljust(w)}  {n / total:>13.1%}  {sc / total:>11.1%}" if total else f"  {c}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", default=str(PATHS.KMA_RAW_DIR))
    ap.add_argument("--source", choices=["asos", "aws"])
    ap.add_argument("--mock", action="store_true")
    a = ap.parse_args(argv)
    root = Path(a.root)
    if a.mock:
        import kma_raw_fetcher as kf
        root = Path(tempfile.mkdtemp(prefix="kma_mock_"))
        kf.run(kf.Config(root, ["asos", "aws"], "daily", date(2025, 12, 30), date(2026, 1, 2), mock=True))
        print(f"(mock 데이터: {root})")
    if not root.exists():
        print(f"경로 없음: {root}", file=sys.stderr)
        return 1
    summarize_stations(root)
    for src in ([a.source] if a.source else ["asos", "aws"]):
        summarize_dataset(root, src, "daily")
    return 0


if __name__ == "__main__":
    sys.exit(main())
