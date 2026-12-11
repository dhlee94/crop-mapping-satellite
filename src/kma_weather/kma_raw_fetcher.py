"""KMA API 허브(apihub.kma.go.kr) ASOS/AWS 원본(Raw) 기상 데이터 수집기.

원칙: 가공 없음. API 가 돌려준 모든 필드를 '문자열 그대로' 저장한다.
      (GDD, 결측 보간, 결측 코드(-9, -9.0, -99.0, '') 치환, 컬럼 필터링 모두 하지 않음)
      추가하는 컬럼은 수집 시각 `fetched_at`(와 AWS 의 요소명 `obs`)뿐.

사용 API (모두 authKey 인증, 응답은 CP949 텍스트)
    ASOS 일자료   kma_sfcdd3.php   tm1/tm2=YYYYMMDD,     stn=0(전체)            -- 동작 확인됨
    AWS 일통계    sfc_aws_day.php  tm1/tm2=YYYYMMDD, obs=<요소>, stn=0, disp=1  -- 동작 확인됨
                                    (ASOS 포함 약 727개 지점, 요소 1개/호출 -> 긴 형식(long)으로 저장)
    지점 메타     stn_inf.php      inf=SFC(ASOS) | AWS
    시간자료는 수집하지 않는다 (일자료만).

저장 구조
    data/raw/stations_asos.parquet, data/raw/stations_aws.parquet
    data/raw/{source}/daily/year=YYYY/data.parquet          (source: asos|aws)
    data/raw/{source}/daily/year=YYYY/_parts/*.parquet      (체크포인트)
    data/raw/{source}/daily/year=YYYY/_SUCCESS              (연도 완료 표시)
    data/raw/{source}/daily/_header.txt                     (원본 헤더 줄: 컬럼명 해석용)

재실행: _SUCCESS 가 있는 연도는 건너뛰고, 아니면 _parts 에 이미 있는 조각은 건너뛴다.

    $env:KMA_API_KEY="<authKey>"           # bash: export KMA_API_KEY=...
    python kma_raw_fetcher.py --start 2025-09-01 --end 2026-10-31
    python kma_raw_fetcher.py --mock --out /tmp/kma_mock     # API 키 없이 동작 확인
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import argparse
import logging
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

log = logging.getLogger("kma_raw")

HUB = os.environ.get("KMA_HUB_URL", "https://apihub.kma.go.kr/api/typ01/url")
ENDPOINTS = {("asos", "daily"): "kma_sfcdd3.php", ("aws", "daily"): "sfc_aws_day.php"}
STATION_INF = {"asos": "SFC", "aws": "AWS"}
# AWS 일통계가 제공하는 요소 전부 (API 허브 문서 기준). --aws-obs 로 줄일 수 있다.
AWS_OBS = ["rn_day", "ta_max", "ta_min", "ta_max_dif", "ta_max_min", "ta_min_dif",
           "ws_max", "ws_ins_max", "sd_tot_max", "sd_day_max"]
AWS_COLS = ["tm", "stn", "lon", "lat", "ht", "val", "stn_name"]


class ApiError(RuntimeError):
    """재시도해도 소용없는 오류 (인증/활용신청/형식)."""


class RetryableError(RuntimeError):
    """일시적 오류 (429, 5xx, 네트워크)."""


# ----------------------------------------------------------------------------------------------
# HTTP
# ----------------------------------------------------------------------------------------------
class HubClient:
    def __init__(self, api_key: str, min_interval: float = 0.3, max_retries: int = 6, timeout: float = 180.0):
        import requests

        self._requests = requests
        self.key = api_key.strip()
        self.min_interval, self.max_retries, self.timeout = min_interval, max_retries, timeout
        self._last = 0.0
        self.session = requests.Session()

    def _throttle(self):
        wait = self.min_interval - (time.monotonic() - self._last)
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def get_text(self, name: str, params: dict) -> str:
        url = f"{HUB}/{name}"
        params = {**params, "authKey": self.key}
        for attempt in range(self.max_retries + 1):
            self._throttle()
            try:
                r = self.session.get(url, params=params, timeout=self.timeout)
                if r.status_code in (429, 500, 502, 503, 504):
                    raise RetryableError(f"HTTP {r.status_code}")
                text = r.content.decode("cp949", errors="replace")
                _check_error_body(text, r.status_code)
                return text
            except (RetryableError, self._requests.ConnectionError, self._requests.Timeout) as e:
                if attempt == self.max_retries:
                    raise
                delay = min(120.0, 2.0 ** attempt) + random.uniform(0, 1)
                log.warning("재시도 %d/%d (%.1fs 후): %s", attempt + 1, self.max_retries, delay, e)
                time.sleep(delay)
        raise AssertionError("unreachable")


def _check_error_body(text: str, http: int) -> None:
    """API 허브 오류는 JSON {"result": {"status": 403, "message": ...}} 로 온다."""
    s = text.lstrip()
    if s.startswith("{") and '"status"' in s[:200]:
        m = re.search(r'"status"\s*:\s*(\d+)', s)
        code = int(m.group(1)) if m else http
        msg = re.search(r'"message"\s*:\s*"([^"]*)"', s)
        msg = msg.group(1) if msg else s[:200]
        if code in (429, 500, 502, 503, 504):
            raise RetryableError(f"status {code}: {msg}")
        raise ApiError(f"status {code}: {msg}")
    if http >= 400:
        raise ApiError(f"HTTP {http}: {s[:200]}")


# ----------------------------------------------------------------------------------------------
# 파서 (원본 값은 문자열 그대로)
# ----------------------------------------------------------------------------------------------
_RULER = re.compile(r"^\d+$")


def _is_noise(body: str) -> bool:
    s = body.strip()
    return (not s or s.startswith("START") or s.startswith("7777") or bool(_RULER.match(s))
            or set(s) <= set("-= "))


def split_blocks(text: str) -> tuple[list[str], list[str]]:
    """(헤더 줄들, 데이터 줄들). 시작/끝 표시, 눈금자, 구분선은 버린다."""
    hdr, data = [], []
    for ln in text.splitlines():
        if not ln.strip():
            continue
        if ln.startswith("#"):
            if not _is_noise(ln[1:]):
                hdr.append(ln)
        else:
            data.append(ln)
    return hdr, data


def _tokens(line: str):
    return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", line)]


def _align(hdr_line: str, data_line: str, ncols: int) -> list[str]:
    """헤더 한 줄의 토큰을 데이터 열에 맞춘다. 개수가 같으면 순서대로, 아니면 끝/시작 위치로."""
    ht = _tokens(" " + hdr_line[1:])
    if len(ht) == ncols:
        return [t[0] for t in ht]
    dt = _tokens(data_line)
    out = [""] * ncols
    for text, s, e in ht:
        best = min(range(len(dt)), key=lambda i: min(abs(dt[i][2] - e), abs(dt[i][1] - s)))
        if min(abs(dt[best][2] - e), abs(dt[best][1] - s)) <= 2 and not out[best]:
            out[best] = text
    return out


def _clean(tok: str) -> str:
    return re.sub(r"[^0-9A-Za-z_]+", "", tok)


def derive_columns(hdr: list[str], first_data: str, ncols: int) -> list[str]:
    """첫 헤더 줄의 이름을 쓰되, 중복이면 다음 헤더 줄 토큰을 붙여 구분한다 (예: TA -> TA_MAX).
    그래도 겹치면 숫자 접미사. 원본 헤더 줄은 _header.txt 에 따로 저장된다."""
    rows = [_align(h, first_data, ncols) for h in hdr] or [[""] * ncols]
    names = [_clean(rows[0][i]) or f"COL{i}" for i in range(ncols)]
    for depth in range(1, len(rows)):
        cnt = pd.Series(names).value_counts()
        dup = [i for i, n in enumerate(names) if cnt[n] > 1]
        if not dup:
            break
        for i in dup:
            extra = _clean(rows[depth][i])
            if extra:
                names[i] = f"{names[i]}_{extra}"
    seen: dict[str, int] = {}
    for i, n in enumerate(names):
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f"{n}_{seen[n]}"
    return names


def parse_fixed(text: str) -> tuple[pd.DataFrame, list[str]]:
    """공백 구분 고정폭 텍스트(kma_sfcdd3, stn_inf) -> (문자열 DataFrame, 원본 헤더 줄)."""
    hdr, data = split_blocks(text)
    if not data:
        return pd.DataFrame(), hdr
    # 열 개수는 첫 헤더 줄 기준. 마지막 열에 공백이 든 값(예: stn_inf 의 주소)은 남는 토큰을 합쳐 그대로 둔다.
    ncols = len(_tokens(" " + hdr[0][1:])) if hdr else len(data[0].split())
    cols = derive_columns(hdr, data[0], ncols)
    rows = []
    for ln in data:
        tok = ln.split(None, ncols - 1)
        if len(tok) != ncols:
            raise ApiError(f"열 개수 불일치 (기대 {ncols}, 실제 {len(tok)}): {ln[:120]}")
        rows.append([t.strip() for t in tok])
    return pd.DataFrame(rows, columns=cols, dtype="string"), hdr


def parse_aws_csv(text: str) -> pd.DataFrame:
    """sfc_aws_day (disp=1): 'YYYYMMDD,stn,lon,lat,ht,val,이름=' . 줄 끝 '=' 는 형식 표지라 떼고 나머지는 원문."""
    _, data = split_blocks(text)
    rows = []
    for ln in data:
        f = ln.rstrip().rstrip("=").split(",")
        if len(f) < 6:
            raise ApiError(f"AWS 행 형식 오류: {ln[:120]}")
        f = f[:6] + [",".join(f[6:])]
        rows.append(f)
    return pd.DataFrame(rows, columns=AWS_COLS, dtype="string")


# ----------------------------------------------------------------------------------------------
# Mock (API 키 없이 파이프라인 시험). 결측 코드를 일부러 섞어 '원본 보존'을 확인할 수 있게 한다.
# ----------------------------------------------------------------------------------------------
class MockClient:
    ASOS = ["108", "159", "184"]
    AWS = ["108", "400", "401", "402"]

    def __init__(self):
        self.calls = 0

    def get_text(self, name: str, params: dict) -> str:
        self.calls += 1
        if name == "stn_inf.php":
            ids = self.ASOS if params["inf"] == "SFC" else self.AWS
            return self._stations(ids)
        if name == "sfc_aws_day.php":
            return self._aws(params)
        return self._asos(name, params)

    @staticmethod
    def _days(params):
        t0 = datetime.strptime(str(params["tm1"])[:8], "%Y%m%d")
        t1 = datetime.strptime(str(params["tm2"])[:8], "%Y%m%d")
        while t0 <= t1:
            yield t0
            t0 += timedelta(days=1)

    @staticmethod
    def _stations(ids):
        out = ["#START7777", "# STN        LON        LAT      HT STN  STN_KO",
               "#  ID      degee     degree       m  AD --------"]
        for s in ids:
            out.append(f"{s:>5} {127.5:>10.5f} {36.5:>10.5f} {20.0:>7.2f} 105  이름{s}")
        return "\n".join(out + ["#7777END"])

    def _asos(self, name, params):
        head = ["#START7777", "#2345678901234567890123456789012345678901234567890123456789",
                "# YYMMDD   STN    WS    WS    TA    TA    RN",
                "#    KST    ID   AVG   MAX   AVG   MAX   DAY",
                "#               m/s   m/s     C     C    mm"]
        rows, n = [], 0
        for stn in self.ASOS:
            for d in self._days(params):
                ws = "-9.0" if n % 11 == 0 else "2.8"
                rn = "-9.00" if n % 5 else "0.0"       # 결측 코드 (자릿수가 제각각임을 흉내)
                ts = d.strftime("%Y%m%d")
                rows.append(f"{ts:>8} {stn:>5} {ws:>5} {'5.7':>5} {10 + n % 15:>5.1f} {'12.0':>5} {rn:>5}")
                n += 1
        return "\n".join(head + rows + ["#7777END"])

    def _aws(self, params):
        out = ["#START7777", "# YYMMDD   STN         LON          LAT       HT      VAL",
               "#    KST    ID        (deg)        (deg)     (m)         "]
        n = 0
        for d in self._days(params):
            for stn in self.AWS:
                val = "-99.0" if n % 9 == 0 else f"{n % 20 - 5.0:.1f}"
                out.append(f"{d:%Y%m%d},{stn},127.50000000,36.50000000,20.00,{val},지점{stn}=")
                n += 1
        return "\n".join(out + ["#7777END"])


# ----------------------------------------------------------------------------------------------
# 수집
# ----------------------------------------------------------------------------------------------
@dataclass
class Config:
    out: Path
    sources: list[str]
    freq: str
    start: date
    end: date
    mock: bool = False
    aws_obs: tuple = tuple(AWS_OBS)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _atomic_parquet(df: pd.DataFrame, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def fetch_stations(client, cfg: Config, source: str) -> pd.DataFrame:
    path = cfg.out / f"stations_{source}.parquet"
    if path.exists():
        log.info("지점 메타 있음, 건너뜀: %s", path)
        return pd.read_parquet(path)
    text = client.get_text("stn_inf.php", {"inf": STATION_INF[source], "stn": "", "tm": "", "help": 0})
    df, hdr = parse_fixed(text)
    if df.empty:
        raise ApiError(f"{source} 지점 메타가 비어 있음")
    df["fetched_at"] = _now()
    _atomic_parquet(df, path)
    path.with_suffix(".header.txt").write_text("\n".join(hdr), encoding="utf-8")
    log.info("지점 메타 저장: %s (%d행)", path, len(df))
    return df


def periods_for_year(year: int, freq: str, start: date, end: date) -> list[tuple[date, date]]:
    """연도 안의 요청 구간 (연 1회)."""
    lo, hi = max(start, date(year, 1, 1)), min(end, date(year, 12, 31))
    return [(lo, hi)] if lo <= hi else []


def _jobs(cfg: Config, source: str, a: date, b: date):
    """(조각 키, API 이름, 파라미터) 목록."""
    t1, t2 = a.strftime("%Y%m%d"), b.strftime("%Y%m%d")
    name = ENDPOINTS[(source, cfg.freq)]
    if source == "asos":
        return [("all", name, {"tm1": t1, "tm2": t2, "stn": 0, "help": 0})]
    return [(obs, name, {"obs": obs, "tm1": t1, "tm2": t2, "stn": 0, "disp": 1, "help": 0}) for obs in cfg.aws_obs]


def _to_frame(source: str, key: str, text: str, ydir_hdr: Path) -> pd.DataFrame:
    if source == "aws":
        df = parse_aws_csv(text)
        if len(df):
            df["obs"] = key
    else:
        df, hdr = parse_fixed(text)
        if hdr and not ydir_hdr.exists():
            ydir_hdr.parent.mkdir(parents=True, exist_ok=True)
            ydir_hdr.write_text("\n".join(hdr), encoding="utf-8")
    if len(df):
        df["fetched_at"] = _now()
    return df


def collect_year(client, cfg: Config, source: str, year: int) -> Path | None:
    if (source, cfg.freq) not in ENDPOINTS:
        raise ApiError(f"{source}/{cfg.freq} 는 지원하지 않음 (지원: {sorted(ENDPOINTS)})")
    base = cfg.out / source / cfg.freq
    ydir = base / f"year={year}"
    final, parts, ok = ydir / "data.parquet", ydir / "_parts", ydir / "_SUCCESS"
    if ok.exists():
        log.info("[%s/%s/%d] 완료됨, 건너뜀", source, cfg.freq, year)
        return final
    periods = periods_for_year(year, cfg.freq, cfg.start, cfg.end)
    if not periods:
        return None
    jobs = [(k, n, p, a, b) for a, b in periods for k, n, p in _jobs(cfg, source, a, b)]
    for i, (key, name, params, a, b) in enumerate(jobs, 1):
        pf = parts / f"{key}_{a:%Y%m%d}_{b:%Y%m%d}.parquet"
        if pf.exists():
            continue
        df = _to_frame(source, key, client.get_text(name, params), base / "_header.txt")
        # 빈 응답도 조각으로 남겨 재실행 때 다시 묻지 않는다 (0행)
        _atomic_parquet(df if len(df.columns) else pd.DataFrame({"fetched_at": pd.Series([], dtype="string")}), pf)
        log.info("[%s/%s/%d] %d/%d 조각 %s (%d행)", source, cfg.freq, year, i, len(jobs), pf.stem, len(df))
    frames = [f for f in (pd.read_parquet(p) for p in sorted(parts.glob("*.parquet"))) if len(f)]
    df = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    _atomic_parquet(df, final)
    ok.write_text(_now(), encoding="utf-8")
    log.info("[%s/%s/%d] 저장: %s (%d행)", source, cfg.freq, year, final, len(df))
    return final


def run(cfg: Config, client=None) -> None:
    if client is None:
        if cfg.mock:
            client = MockClient()
        else:
            key = os.environ.get("KMA_API_KEY")
            if not key:
                raise SystemExit("환경변수 KMA_API_KEY 가 없습니다. (API 키 없이 시험하려면 --mock)")
            client = HubClient(key)
    for source in cfg.sources:
        if (source, cfg.freq) not in ENDPOINTS:
            log.warning("[%s/%s] 지원하지 않는 조합, 건너뜀", source, cfg.freq)
            continue
        st = fetch_stations(client, cfg, source)
        log.info("[%s] 지점 %d개, 기간 %s ~ %s (%s)", source, len(st), cfg.start, cfg.end, cfg.freq)
        for year in range(cfg.start.year, cfg.end.year + 1):
            collect_year(client, cfg, source, year)


def parse_args(argv=None) -> Config:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--start", required=True, help="YYYY-MM-DD")
    ap.add_argument("--end", required=True, help="YYYY-MM-DD")
    ap.add_argument("--source", choices=["asos", "aws", "both"], default="both")
    ap.add_argument("--out", default=str(PATHS.KMA_RAW_DIR), help="저장 루트 (기본: configs/paths.py 의 KMA_RAW_DIR)")
    ap.add_argument("--aws-obs", nargs="+", default=AWS_OBS, choices=AWS_OBS, help="AWS 일통계 요소 (기본: 전부)")
    ap.add_argument("--mock", action="store_true", help="API 호출 없이 가짜 응답으로 동작 확인")
    ap.add_argument("-v", "--verbose", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    start, end = date.fromisoformat(a.start), date.fromisoformat(a.end)
    if start > end:
        ap.error("--start 가 --end 보다 늦습니다")
    return Config(Path(a.out), ["asos", "aws"] if a.source == "both" else [a.source], "daily", start, end,
                  a.mock, tuple(a.aws_obs))


if __name__ == "__main__":
    run(parse_args())
