"""필지-픽셀 매칭 전략 5종 × Table 3 분광지수 10종을 Sentinel-2 L2A (Planetary Computer)에서 추출.

전략 (필지-픽셀 매칭 전략 비교 그림 기준):
    full    Full-pixels            필지와 (면적>0 으로) 교차하는 모든 픽셀의 단순 평균
    center  Pixel-center inclusion 픽셀 중심점이 필지 내부인 픽셀의 단순 평균
    area    Area-weighted          필지-픽셀 교차 면적 비율 가중 평균
    pcs1    PCS 1x1                필지 내부 중심점이 속한 픽셀 1개 (경계로 클리핑하지 않음)
    pcs3    PCS 3x3                그 픽셀 중심의 3x3 윈도우 평균 (경계로 클리핑하지 않음)

지수 (Table 3 - 분광 식생지수 10종; 생육계절 지표는 추출하지 않음):
    NDVI EVI NDRE MCARI LSWI PSRI EBI BSI NDSVI NDRI
    Blue=B02 Green=B03 Red=B04 RE1=B05 RE2=B06 NIRb=B08 SWIR1=B11 SWIR2=B12

처리 방식
    - 모든 계산은 Sentinel-2 10m 격자. 20m 밴드(B05 B06 B11 B12, SCL)는 Nearest 로 2x2 복제.
    - 지수는 '픽셀 단위'로 먼저 계산하고 그 다음 전략별로 평균한다 (비의 평균).
    - 무효 픽셀: 8개 밴드 중 하나라도 DN==0 이거나 SCL 이 --scl-bad 에 속함. 분모 0 이면 해당 지수만 제외.
      반사율 = (DN + offset)/10000, 0.0001 미만은 0.0001 로 클립(분모 폭주 방지).
    - 장면 푸트프린트에 필지 전체가 들어가는 경우만 계산 (타일 가장자리 필지는 이웃 타일 장면에서 계산됨).
    - 결과는 장면×지역 단위 parquet (out/parts/<지역>/<장면>.parquet, 이어받기 가능) -> 마지막에 하나로 병합.

사용:
    python -m s2fields.pixelmatch --geojson "data/raw/필지 지역_작물" --start 2025-10-01 --end 2026-10-31 --out data/interim/sentinel2/pixelmatch
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import argparse
import warnings
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.windows import Window
from shapely.geometry import shape
from shapely.prepared import prep

warnings.filterwarnings("ignore", category=DeprecationWarning, module=r"s2fields\.pixelmatch")
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
RES = 10.0
STRATEGIES = ["full", "center", "area", "pcs1", "pcs3"]
# 사분위 평균(IQM): 픽셀 집합은 기존 전략과 같고, 집계만 'q25~q75 사이 값의 평균'.
#   iqm_center = center 픽셀 집합(중심점이 필지 내부), iqm_full = full 픽셀 집합(교차하는 모든 픽셀)
#   지수별로 따로 사분위를 구하고(선형보간 percentile), q25 <= x <= q75 인 값만 평균. 유효 값이 4개 미만이면 단순 평균.
EXTRA_STRATEGIES = {"iqm_center": "center", "iqm_full": "full",
                    "median_center": "center", "median_full": "full", "wmedian_area": "area",
                    }
EXTRA_STRATEGIES.update({f"{s}_{k}": s for s in ("full", "center", "area", "pcs3") for k in ("std", "q25", "q75")})


def aggregate_dist(v: np.ndarray, w: np.ndarray, kind: str, weighted: bool = False):
    """필지 안 픽셀 분포 통계: std(ddof=0) / q25 / q75. 반환 형식은 aggregate 와 같다.
    weighted=True(area 집합)면 겹친 면적 가중 std 와 가중 분위수(누적 가중치 기준)."""
    wsum = w.sum()
    ok = v[:, 10]
    vf = float((w * ok).sum() / wsum) if wsum > 0 else np.nan
    x = v[:, :10].astype("float64")
    m = np.full(10, np.nan)
    for k in range(10):
        fin = np.isfinite(x[:, k])
        c = x[fin, k]
        if len(c) == 0:
            continue
        if not weighted or len(c) == 1:
            m[k] = c.std() if kind == "std" else np.percentile(c, 25 if kind == "q25" else 75)
            continue
        ww = w[fin]
        if kind == "std":
            mu = (ww * c).sum() / ww.sum()
            m[k] = np.sqrt((ww * (c - mu) ** 2).sum() / ww.sum())
        else:
            o = np.argsort(c)
            cw = np.cumsum(ww[o])
            m[k] = c[o][np.searchsorted(cw, (0.25 if kind == "q25" else 0.75) * cw[-1])]
    return len(w), int((ok > 0).sum()), vf, m


DIST_SETS = ("full", "center", "area", "pcs3")
DIST_STRATEGIES = {f"{s}_{k}": s for s in DIST_SETS for k in ("std", "q25", "q75")}


def pick_aggregator(st: str):
    if st in DIST_STRATEGIES:
        s, k = st.rsplit("_", 1)
        return lambda v, w: aggregate_dist(v, w, k, weighted=(s == "area"))
    if st.startswith("iqm_"):
        return aggregate_iqm
    if st == "wmedian_area":
        return lambda v, w: aggregate_median(v, w, weighted=True)
    if st.startswith("median_"):
        return aggregate_median
    return aggregate
INDICES = ["NDVI", "EVI", "NDRE", "MCARI", "LSWI", "PSRI", "EBI", "BSI", "NDSVI", "NDRI"]
BANDS = ["B02", "B03", "B04", "B05", "B06", "B08", "B11", "B12", "SCL"]
SCL_BAD_DEFAULT = [0, 1, 3, 8, 9, 10, 11]
GDAL_ENV = dict(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",
                GDAL_HTTP_MAX_RETRY="4", GDAL_HTTP_RETRY_DELAY="1", VSI_CACHE="TRUE")


# --------------------------------------------------------------------------- 필지 -> 픽셀 매칭
class Field:
    __slots__ = ("props", "wgs", "pix", "bbox")

    def __init__(self, props, wgs, pix, bbox):
        self.props, self.wgs, self.pix, self.bbox = props, wgs, pix, bbox


def build_field(ft, tr) -> Field | None:
    """필지 하나의 전략별 (전역 픽셀 iy, ix, 가중치). 전역 인덱스 = floor(UTM 좌표 / 10m)."""
    wgs = shape(ft["geometry"])
    gu = shapely.transform(wgs, lambda c: np.column_stack(tr.transform(c[:, 0], c[:, 1])))
    if not gu.is_valid:
        gu = shapely.make_valid(gu)
    if gu.is_empty:
        return None
    minx, miny, maxx, maxy = gu.bounds
    ix0, ix1 = int(np.floor(minx / RES)), int(np.floor(maxx / RES))
    iy0, iy1 = int(np.floor(miny / RES)), int(np.floor(maxy / RES))
    XX, YY = np.meshgrid(np.arange(ix0, ix1 + 1), np.arange(iy0, iy1 + 1))
    xx, yy = XX.ravel(), YY.ravel()
    boxes = shapely.box(xx * RES, yy * RES, (xx + 1) * RES, (yy + 1) * RES)
    frac = shapely.area(shapely.intersection(boxes, gu)) / (RES * RES)
    touch = frac > 1e-6
    inside = shapely.contains_xy(gu, xx * RES + RES / 2, yy * RES + RES / 2)

    c = gu.centroid
    if not gu.contains(c):
        c = gu.representative_point()
    cx, cy = int(np.floor(c.x / RES)), int(np.floor(c.y / RES))
    dy, dx = np.meshgrid([-1, 0, 1], [-1, 0, 1], indexing="ij")

    def sel(m, w=None):
        return (yy[m], xx[m], (np.ones(int(m.sum())) if w is None else w[m]).astype("float64"))

    pix = {
        "full": sel(touch),
        "center": sel(inside),
        "area": sel(touch, frac),
        "pcs1": (np.array([cy]), np.array([cx]), np.ones(1)),
        "pcs3": ((cy + dy).ravel(), (cx + dx).ravel(), np.ones(9)),
    }
    bbox = (min(iy0, cy - 1), max(iy1, cy + 1), min(ix0, cx - 1), max(ix1, cx + 1))
    return Field(ft["properties"], wgs, pix, bbox)


def load_region(path: Path, epsg: int):
    import json
    feats = json.load(open(path, encoding="utf-8"))["features"]
    tr = Transformer.from_crs(4326, epsg, always_xy=True)
    fields = [f for f in (build_field(ft, tr) for ft in feats) if f is not None]
    return feats, fields


def block_groups(fields, blk: int):
    g: dict = {}
    for f in fields:
        g.setdefault((f.bbox[0] // blk, f.bbox[2] // blk), []).append(f)
    return list(g.values())


# --------------------------------------------------------------------------- 지수
def _div(num, den):
    out = np.full(np.broadcast(num, den).shape, np.nan, dtype="float32")
    np.divide(num, den, out=out, where=(den != 0))
    return out


def compute_indices(r: dict, valid: np.ndarray) -> np.ndarray:
    """(h, w, 11) float32 : 지수 10개 + 유효 플래그. 무효/비유한 값은 NaN."""
    B, G, R, RE1, RE2 = r["B02"], r["B03"], r["B04"], r["B05"], r["B06"]
    N, S1, S2 = r["B08"], r["B11"], r["B12"]
    with np.errstate(all="ignore"):
        idx = [
            _div(N - R, N + R),                                      # NDVI
            _div(2.5 * (N - R), N + 6 * R - 7.5 * B + 1),            # EVI
            _div(N - RE2, N + RE2),                                  # NDRE
            ((RE1 - R) - 0.2 * (RE1 - G)) * _div(RE1, R),            # MCARI
            _div(N - S1, N + S1),                                    # LSWI
            _div(R - B, RE2),                                        # PSRI
            _div(R + G + B, _div(G, B) * (R - B + 1)),               # EBI
            _div(S1 + R - N - B, S1 + R + N + B),                    # BSI
            _div(S1 - R, S1 + R),                                    # NDSVI
            _div(R - S2, R + S2),                                    # NDRI
        ]
    out = np.stack(idx, axis=-1).astype("float32")
    out[~np.isfinite(out)] = np.nan
    out[~valid] = np.nan
    return np.concatenate([out, valid[..., None].astype("float32")], axis=-1)


def aggregate(v: np.ndarray, w: np.ndarray):
    """v: (n, 11) 지수+유효플래그, w: (n,) 가중치 -> (n_pix, n_valid, valid_frac, 지수 평균 10개)."""
    wsum = w.sum()
    ok = v[:, 10]
    n_valid = int((ok > 0).sum())
    vf = float((w * ok).sum() / wsum) if wsum > 0 else np.nan
    x = v[:, :10].astype("float64")
    fin = np.isfinite(x)
    ww = w[:, None] * fin
    s = ww.sum(0)
    num = (np.where(fin, x, 0.0) * w[:, None]).sum(0)
    m = np.where(s > 0, num / np.where(s > 0, s, 1), np.nan)
    return len(w), n_valid, vf, m


def aggregate_median(v: np.ndarray, w: np.ndarray, weighted: bool = False):
    """중앙값. weighted=True 면 가중치(겹친 면적)를 쓰는 가중 중앙값(누적 가중치 50% 지점)."""
    wsum = w.sum()
    ok = v[:, 10]
    vf = float((w * ok).sum() / wsum) if wsum > 0 else np.nan
    x = v[:, :10].astype("float64")
    m = np.full(10, np.nan)
    for k in range(10):
        fin = np.isfinite(x[:, k])
        c = x[fin, k]
        if len(c) == 0:
            continue
        if not weighted or len(c) == 1:
            m[k] = np.median(c)
            continue
        ww = w[fin]
        o = np.argsort(c)
        cw = np.cumsum(ww[o])
        m[k] = c[o][np.searchsorted(cw, 0.5 * cw[-1])]
    return len(w), int((ok > 0).sum()), vf, m


def aggregate_iqm(v: np.ndarray, w: np.ndarray):
    """사분위 평균. 가중치는 쓰지 않는다(픽셀 집합만 정함). 반환 형식은 aggregate 와 같다."""
    wsum = w.sum()
    ok = v[:, 10]
    vf = float((w * ok).sum() / wsum) if wsum > 0 else np.nan
    x = v[:, :10].astype("float64")
    m = np.full(10, np.nan)
    for k in range(10):
        c = x[:, k]
        c = c[np.isfinite(c)]
        if len(c) == 0:
            continue
        if len(c) < 4:
            m[k] = c.mean()
            continue
        q1, q3 = np.percentile(c, [25, 75])
        m[k] = c[(c >= q1) & (c <= q3)].mean()
    return len(w), int((ok > 0).sum()), vf, m


# --------------------------------------------------------------------------- 장면 처리
def _read(ds, r0, c0, h, w):
    for attempt in range(4):
        try:
            if abs(ds.res[0] - RES) < 0.5:
                return ds.read(1, window=Window(c0, r0, w, h))
            return ds.read(1, window=Window(c0 / 2, r0 / 2, w / 2, h / 2), out_shape=(h, w),
                           resampling=Resampling.nearest)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))


def process_item(item, blocks, scene_id, args) -> pd.DataFrame:
    import planetary_computer as pc
    item = pc.sign(item)
    foot = prep(shape(item.geometry))
    offset = -1000 if float(item.properties.get("s2:processing_baseline", "04.00")) >= 4.0 else 0
    base = dict(scene_id=scene_id, item_id=item.id, date=item.datetime.date().isoformat(),
                tile=item.id.split("_")[4], cloud_cover=round(item.properties["eo:cloud_cover"], 1))
    rows = []
    with rasterio.Env(**GDAL_ENV):
        dss = {b: rasterio.open(item.assets[b].href) for b in BANDS}
        try:
            T = dss["B04"].transform
            H, W = dss["B04"].height, dss["B04"].width
            ox, oy = int(round(T.c / RES)), int(round(T.f / RES))   # 전역 인덱스: 좌측 열, 상단 가장자리
            for blk in blocks:
                sel = []
                for f in blk:
                    iy0, iy1, ix0, ix1 = f.bbox
                    rt, rb, cl, cr = oy - 1 - iy1, oy - 1 - iy0, ix0 - ox, ix1 - ox
                    if rt < 0 or cl < 0 or rb >= H or cr >= W or not foot.contains(f.wgs):
                        continue
                    sel.append((f, rt, rb, cl, cr))
                if not sel:
                    continue
                r0 = min(s[1] for s in sel) & ~1
                c0 = min(s[3] for s in sel) & ~1
                r1 = (max(s[2] for s in sel) + 2) & ~1
                c1 = (max(s[4] for s in sel) + 2) & ~1
                h, w = r1 - r0, c1 - c0
                dn = {b: _read(dss[b], r0, c0, h, w) for b in BANDS}
                valid = np.ones((h, w), bool)
                refl = {}
                for b in BANDS[:-1]:
                    valid &= dn[b] > 0
                    refl[b] = np.clip((dn[b].astype("float32") + offset) / 10000, 1e-4, None)
                if not args.no_scl:
                    valid &= ~np.isin(dn["SCL"], args.scl_bad)
                S = compute_indices(refl, valid)
                for f, *_ in sel:
                    for st in args.strategies:
                        iy, ix, wt = f.pix[EXTRA_STRATEGIES.get(st, st)]
                        v = S[oy - 1 - iy - r0, ix - ox - c0]
                        n, nv, vf, m = pick_aggregator(st)(v, wt)
                        rows.append([f.props.get("field_id"), f.props.get("region"), f.props.get("crop"),
                                     f.props.get("year_season"), st, n, nv, vf, *m])
        finally:
            for d in dss.values():
                d.close()
    cols = ["field_id", "region", "crop", "year_season", "strategy", "n_pix", "n_valid", "valid_frac", *INDICES]
    df = pd.DataFrame(rows, columns=cols)
    for k, val in base.items():
        df.insert(list(base).index(k), k, val)
    for c in ["valid_frac", *INDICES]:
        df[c] = df[c].astype("float32")
    for c in ["n_pix", "n_valid"]:
        df[c] = df[c].astype("int16")
    return df


# --------------------------------------------------------------------------- 실행
def pc_key(item_id: str):
    p = item_id.split("_")          # S2B_MSIL2A_20251008T021621_R060_T52SCH_<처리시각>
    return p[2], p[4]


def gee_key(scene_id: str):
    a, _, t = scene_id.split("_")   # 20251008T021621_20251008T022321_T52SCH
    return a, t


def region_scenes(stats_dir: Path | None, stem: str):
    """기존 GEE 통계에서 '유효 픽셀이 있는 필지가 하나라도 있었던' 장면만 -> {(sensing, tile): gee_scene_id}.

    <지역>_scenes.csv 가 있으면 valid_fields>0, 없으면 <지역>_stats_10m.csv 의 valid_frac>0 로 판단.
    """
    if not stats_dir:
        return None
    p = stats_dir / stem / f"{stem}_scenes.csv"
    if p.exists():
        d = pd.read_csv(p)
        return {gee_key(s): s for s in d.loc[d["valid_fields"] > 0, "scene_id"]}
    p = stats_dir / stem / f"{stem}_stats_10m.csv"
    if p.exists():
        d = pd.read_csv(p, usecols=["scene_id", "valid_frac"])
        return {gee_key(s): s for s in d.loc[d["valid_frac"] > 0, "scene_id"].unique()}
    return None


def run_region(path: Path, args):
    import planetary_computer as pc
    from pystac_client import Client

    import json
    stem = path.stem
    raw = json.load(open(path, encoding="utf-8"))["features"]
    xs, ys = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for x in c:
                walk(x)
    for ft in raw:
        walk(ft["geometry"]["coordinates"])
    bbox = [min(xs) - 0.002, min(ys) - 0.002, max(xs) + 0.002, max(ys) + 0.002]

    cat = Client.open(STAC_URL, modifier=pc.sign_inplace)
    items = list(cat.search(collections=[COLLECTION], bbox=bbox, datetime=f"{args.start}/{args.end}").items())
    keep = region_scenes(args.stats_dir, stem)
    todo = []
    for it in items:
        k = pc_key(it.id)
        if keep is not None:
            if k not in keep:
                continue
            todo.append((it, keep[k]))
        elif it.properties["eo:cloud_cover"] <= args.max_cloud:
            todo.append((it, it.id))
    todo.sort(key=lambda t: t[0].datetime)
    if args.max_scenes:
        todo = todo[: args.max_scenes]

    part_dir = Path(args.out) / "parts" / stem
    part_dir.mkdir(parents=True, exist_ok=True)
    todo = [(it, sid) for it, sid in todo if not (part_dir / f"{it.id}.parquet").exists()]
    print(f"[{stem}] 필지 {len(raw)} | STAC 장면 {len(items)} | 처리할 장면 {len(todo)}", flush=True)
    if not todo:
        return

    # 같은 UTM 존(타일 CRS)이면 한 번만 매칭 계산
    epsg = int(todo[0][0].properties.get("proj:epsg") or todo[0][0].properties.get("proj:code", "EPSG:32652").split(":")[-1])
    t0 = time.time()
    _, fields = load_region(path, epsg)
    blocks = block_groups(fields, args.block)
    print(f"  매칭 계산 {time.time() - t0:.1f}s | 필지 {len(fields)} | 블록 {len(blocks)}", flush=True)

    def work(it, sid):
        e = int(it.properties.get("proj:epsg") or it.properties["proj:code"].split(":")[-1])
        if e != epsg:
            return it.id, "skip(다른 CRS)", 0
        df = process_item(it, blocks, sid, args)
        tmp = part_dir / f"{it.id}.parquet.tmp"
        df.to_parquet(tmp, index=False)
        tmp.replace(part_dir / f"{it.id}.parquet")
        return it.id, "ok", len(df)

    done = 0
    with ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(work, it, sid): it.id for it, sid in todo}
        for fu in as_completed(futs):
            done += 1
            try:
                iid, st, n = fu.result()
                print(f"  [{done}/{len(todo)}] {iid} {st} {n}행", flush=True)
            except Exception as e:   # 한 장면 실패가 전체를 막지 않게. 재실행하면 실패한 장면만 다시 처리됨
                print(f"  [{done}/{len(todo)}] {futs[fu]} 실패: {type(e).__name__}: {e}", flush=True)


def merge(out: Path):
    files = sorted((out / "parts").rglob("*.parquet"))
    if not files:
        print("병합할 파일 없음")
        return
    df = pd.concat((pd.read_parquet(f) for f in files), ignore_index=True)
    for c in ["scene_id", "item_id", "tile", "region", "crop", "year_season", "strategy"]:
        df[c] = df[c].astype("category")
    df = df.sort_values(["region", "crop", "field_id", "date", "strategy"], kind="stable")
    p = out / "pixelmatch_s2.parquet"
    df.to_parquet(p, index=False)
    print(f"병합: {p} ({len(df):,}행, 필지 {df['field_id'].nunique():,}, 장면 {df['item_id'].nunique():,})")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--geojson", required=True, help="지역별 geojson 폴더")
    ap.add_argument("--start", default="2025-10-01")
    ap.add_argument("--end", default="2026-10-31")
    ap.add_argument("--out", default=str(PATHS.S2_PIXELMATCH_DIR / "pixelmatch"))
    ap.add_argument("--stats-dir", default=str(PATHS.S2_DATA_STATS),
                    help="기존 GEE 통계 폴더. 지역별 *_scenes.csv 에서 valid_fields>0 인 장면만 처리. 'none' 이면 STAC 전체 장면")
    ap.add_argument("--max-cloud", type=float, default=100, help="--stats-dir none 일 때 최대 구름량 %%")
    ap.add_argument("--regions", nargs="+", help="폴더/파일명에 이 문자열이 들어간 지역만")
    ap.add_argument("--workers", type=int, default=4, help="장면 병렬 수")
    ap.add_argument("--block", type=int, default=800, help="블록 크기(픽셀). 흩어진 필지를 묶어서 읽는 단위")
    ap.add_argument("--max-scenes", type=int, help="지역당 장면 수 제한 (시험용)")
    ap.add_argument("--scl-bad", nargs="+", type=int, default=SCL_BAD_DEFAULT)
    ap.add_argument("--no-scl", action="store_true")
    ap.add_argument("--merge-only", action="store_true")
    ap.add_argument("--strategies", nargs="+", default=STRATEGIES, choices=STRATEGIES + list(EXTRA_STRATEGIES),
                    help="추출할 전략 (기본: 기존 5종). 사분위 평균만 새로 뽑으려면 --strategies iqm_center iqm_full "
                         "--out data/interim/sentinel2/pixelmatch_iqm 처럼 별도 폴더에 저장")
    args = ap.parse_args()
    args.stats_dir = None if str(args.stats_dir).lower() == "none" else Path(args.stats_dir)
    out = Path(args.out)
    if not args.merge_only:
        files = sorted(Path(args.geojson).glob("*.geojson"))
        if args.regions:
            files = [f for f in files if any(r in f.stem for r in args.regions)]
        for i, f in enumerate(files, 1):
            print(f"=== {i}/{len(files)} ===", flush=True)
            run_region(f, args)
    merge(out)


if __name__ == "__main__":
    main()
