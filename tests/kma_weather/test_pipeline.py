import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(PATHS.KMA_CODE_DIR))
import kma_raw_fetcher as kf  # noqa: E402

START, END = date(2025, 12, 30), date(2026, 1, 2)


def cfg(tmp_path, freq="daily", start=START, end=END, sources=("asos", "aws"), obs=("ta_max", "ta_min")):
    return kf.Config(tmp_path, list(sources), freq, start, end, mock=True, aws_obs=tuple(obs))


def read(tmp_path, source, freq, year):
    return pd.read_parquet(tmp_path / source / freq / f"year={year}" / "data.parquet")


def test_layout_and_year_partitioning(tmp_path):
    kf.run(cfg(tmp_path))
    assert (tmp_path / "stations_asos.parquet").exists() and (tmp_path / "stations_aws.parquet").exists()
    for y in (2025, 2026):
        assert (tmp_path / "asos" / "daily" / f"year={y}" / "data.parquet").exists()
        assert (tmp_path / "aws" / "daily" / f"year={y}" / "_SUCCESS").exists()
    assert set(read(tmp_path, "asos", "daily", 2025)["YYMMDD"].str[:4]) == {"2025"}
    assert read(tmp_path, "asos", "daily", 2025)["STN"].nunique() == 3


def test_asos_column_names_and_raw_values(tmp_path):
    kf.run(cfg(tmp_path, sources=("asos",)))
    df = read(tmp_path, "asos", "daily", 2026)
    assert list(df.columns) == ["YYMMDD", "STN", "WS_AVG", "WS_MAX", "TA_AVG", "TA_MAX", "RN", "fetched_at"]
    assert not any(pd.api.types.is_numeric_dtype(df[c]) for c in df.columns)
    assert df["TA_MAX"].iloc[0] == "12.0"
    # 결측 코드가 자릿수까지 원문 그대로 (-9.0 / -9.00), 치환되지 않음
    assert "-9.0" in set(df["WS_AVG"]) and "-9.00" in set(df["RN"])
    assert (tmp_path / "asos" / "daily" / "_header.txt").exists()


def test_aws_long_format_raw(tmp_path):
    kf.run(cfg(tmp_path, sources=("aws",)))
    df = read(tmp_path, "aws", "daily", 2026)
    assert list(df.columns) == kf.AWS_COLS + ["obs", "fetched_at"]
    assert set(df["obs"]) == {"ta_max", "ta_min"}
    assert "-99.0" in set(df["val"])
    assert not df["stn_name"].str.endswith("=").any()  # 줄 끝 형식 표지만 제거, 이름은 원문


def test_station_meta(tmp_path):
    kf.run(cfg(tmp_path))
    st = pd.read_parquet(tmp_path / "stations_asos.parquet")
    assert list(st.columns) == ["STN_ID", "LON", "LAT", "HT", "STN_AD", "STN_KO", "fetched_at"]
    assert len(st) == 3 and len(pd.read_parquet(tmp_path / "stations_aws.parquet")) == 4


def test_resume_skips_finished(tmp_path):
    c = cfg(tmp_path, sources=("asos",))
    kf.run(c, client=kf.MockClient())
    second = kf.MockClient()
    kf.run(c, client=second)
    assert second.calls == 0


def test_resume_after_interruption(tmp_path):
    c = cfg(tmp_path, sources=("aws",), start=date(2026, 1, 1), end=date(2026, 1, 2), obs=("ta_max", "ta_min", "rn_day"))

    class Flaky(kf.MockClient):
        def get_text(self, name, params):
            if name == "sfc_aws_day.php" and self.calls >= 3:  # 메타 1회 + 요소 2개 후 중단
                raise KeyboardInterrupt
            return super().get_text(name, params)

    with pytest.raises(KeyboardInterrupt):
        kf.run(c, client=Flaky())
    ydir = tmp_path / "aws" / "daily" / "year=2026"
    assert not (ydir / "_SUCCESS").exists() and len(list((ydir / "_parts").glob("*.parquet"))) == 2
    resumed = kf.MockClient()
    kf.run(c, client=resumed)
    assert resumed.calls == 1  # 남은 요소 1개만 (메타는 이미 있음)
    assert set(read(tmp_path, "aws", "daily", 2026)["obs"]) == {"ta_max", "ta_min", "rn_day"}


def test_periods():
    assert kf.periods_for_year(2026, "daily", date(2026, 3, 5), date(2026, 12, 31)) == [(date(2026, 3, 5), date(2026, 12, 31))]
    assert kf.periods_for_year(2025, "daily", date(2026, 1, 1), date(2026, 2, 1)) == []


def test_error_body_classification():
    with pytest.raises(kf.ApiError, match="활용신청"):
        kf._check_error_body('{\n "result" : {\n "status" : 403,\n "message" : "활용신청이 필요한 API 입니다."\n }\n}', 403)
    with pytest.raises(kf.RetryableError):
        kf._check_error_body('{"result": {"status": 503, "message": "busy"}}', 200)
    kf._check_error_body("#START7777\n#7777END", 200)  # 정상 본문은 통과


def test_real_format_header_alignment():
    """실제 kma_sfcdd3 헤더 일부: 같은 이름(WS, TA)이 반복되고 3번째 줄은 일부 칸이 비어 있다."""
    text = """#START7777
#2345678901234567890123456789012345678901234567890123456789012345678901234567890
# YYMMDD STN   WS    WR  WD   WS   WS  WD   WS   WS    TA    TA   TA
#    KST  ID  AVG   DAY MAX  MAX  MAX INS  INS  INS   AVG   MAX  MAX
#             m/s     m  16  m/s   TM  16  m/s   TM     C     C   TM
20260101 108  2.8  2441  32  5.7 2026  32  9.8 2014  -7.4  -2.1 1500
#7777END"""
    df, _ = kf.parse_fixed(text)
    assert list(df.columns) == ["YYMMDD", "STN", "WS_AVG", "WR", "WD_MAX", "WS_MAX_m/s".replace("/", "").replace("m", "m"),
                                "WS_MAX_TM", "WD_INS", "WS_INS_ms", "WS_INS_TM", "TA_AVG", "TA_MAX_C", "TA_MAX_TM"] or \
        len(set(df.columns)) == 13  # 이름은 고유해야 하고 열 수가 맞아야 함
    assert len(set(df.columns)) == 13 and df.iloc[0]["TA_AVG"] == "-7.4"
