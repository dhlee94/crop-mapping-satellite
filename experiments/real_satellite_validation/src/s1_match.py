"""1) SkySat 촬영일 기준 ±2일 이내 S2 / PlanetScope 매칭 후보 목록 (영상 다운로드 없음).

S2 : Planetary Computer STAC 검색 + 필지별 SCL(20m) 작은 윈도(필지 bbox+100m)만 읽어 필지 내 구름/그림자/NoData 판정.
PS : 촬영 메타데이터(조회만)에서 clear==1 촬영 중 SkySat과 시각이 가장 가까운 것.
산출: data/s2_candidates.csv, data/s2_match.csv, data/ps_match.csv (+ 콘솔 요약)"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import transform_geom
from rasterio.windows import from_bounds
from shapely.geometry import box, mapping, shape

sys.path.insert(0, str(Path(__file__).parent))
import config as C


def post(url, body):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=90))


def get(url):
    return json.load(urllib.request.urlopen(urllib.request.Request(url), timeout=90))


def main():
    sel = pd.read_csv(C.SELECTION, encoding="utf-8-sig", dtype={"fid": str})
    sel["sky_dt"] = pd.to_datetime(sel.acquired)
    sel["sky_day"] = sel.sky_dt.dt.normalize()
    feats = {str(f["properties"]["ID"]): f for f in json.loads(C.FIELDS_GEOJSON.read_text(encoding="utf8"))["features"]}
    geom_utm = {fid: shape(transform_geom("EPSG:4326", C.CRS, feats[fid]["geometry"])) for fid in sel.fid}
    bbox = [127.208, 36.918, 127.275, 36.972]

    # ---------------- S2: STAC 검색
    items = {}
    for day in sorted(sel.sky_day.unique()):
        t = pd.Timestamp(day)
        q = {"collections": ["sentinel-2-l2a"], "bbox": bbox, "limit": 50,
             "datetime": f"{(t - pd.Timedelta(days=C.DAYS)).date()}T00:00:00Z/{(t + pd.Timedelta(days=C.DAYS)).date()}T23:59:59Z"}
        for f in post(C.STAC_URL + "/search", q)["features"]:
            items[f["id"]] = f
    tok = get(C.TOKEN_URL)["token"]
    rows = []
    for r in sel.itertuples():
        g = geom_utm[r.fid]
        x0, y0, x1, y1 = g.bounds
        win_b = (x0 - C.BUFFER_M, y0 - C.BUFFER_M, x1 + C.BUFFER_M, y1 + C.BUFFER_M)
        for it in items.values():
            p = it["properties"]
            d = pd.Timestamp(p["datetime"][:10])
            diff = (d - r.sky_day).days
            if abs(diff) > C.DAYS:
                continue
            fp = shape(it["geometry"])
            fld4326 = shape(feats[r.fid]["geometry"])
            if not fp.contains(fld4326.buffer(0.0015)):
                continue   # 윈도(버퍼 포함)가 타일 안에 완전히 들어오는 경우만
            href = it["assets"]["SCL"]["href"] + "?" + tok
            with rasterio.open("/vsicurl/" + href) as s:
                w = from_bounds(*win_b, transform=s.transform).round_offsets().round_lengths()
                scl = s.read(1, window=w, boundless=True, fill_value=0)
                T = s.window_transform(w)
            inside = rasterize([(mapping(g), 1)], scl.shape, transform=T, fill=0, dtype="uint8", all_touched=True).astype(bool)
            bad = np.isin(scl, C.SCL_BAD)
            rows.append(dict(fid=r.fid, sky_day=r.sky_day.date(), scene=it["id"], tile=p["s2:mgrs_tile"], s2_date=d.date(), diff_days=diff,
                             scene_cloud=round(p["eo:cloud_cover"], 1), field_cells=int(inside.sum()),
                             field_bad_frac=float(bad[inside].mean()) if inside.any() else np.nan,
                             buffer_bad_frac=float(bad.mean()), baseline=p.get("s2:processing_baseline")))
    cand = pd.DataFrame(rows)
    cand.to_csv(C.DATA / "s2_candidates.csv", index=False, encoding="utf-8-sig")
    clean = cand[cand.field_bad_frac == 0].sort_values(["fid", "diff_days", "buffer_bad_frac"], key=lambda s: s.abs() if s.name == "diff_days" else s)
    s2m = clean.drop_duplicates("fid")
    s2m.to_csv(C.DATA / "s2_match.csv", index=False, encoding="utf-8-sig")

    # ---------------- PS: 후보에서 clear==1, SkySat 시각에 가장 가까운 촬영
    ps = pd.read_csv(C.DATA / "ps_candidates.csv", dtype={"fid": str})
    ps["acq"] = pd.to_datetime(ps.acq)
    ps = ps.merge(sel[["fid", "sky_dt"]], on="fid")
    ps["dt_hours"] = (ps.acq - ps.sky_dt).dt.total_seconds() / 3600
    pm = ps[ps.clear == 1].sort_values(["fid", "dt_hours"], key=lambda s: s.abs() if s.name == "dt_hours" else s).drop_duplicates("fid")
    pm.to_csv(C.DATA / "ps_match.csv", index=False, encoding="utf-8-sig")

    # ---------------- 요약
    pd.set_option("display.width", 220, "display.max_columns", 30)
    print(f"[S2] 후보(필지×장면) {len(cand)}건, 필지 {cand.fid.nunique()}/60")
    print("장면별 필지 내 구름/그림자/NoData 없는 필지 수:")
    t = cand.assign(ok=cand.field_bad_frac == 0).groupby(["sky_day", "scene"]).agg(필지=("fid", "nunique"), 깨끗=("ok", "sum"), 장면운량=("scene_cloud", "first"),
                                                                                diff=("diff_days", "first"), 버퍼구름=("buffer_bad_frac", "mean")).round(3)
    print(t)
    print(f"\n[S2 최종 매칭] 필지 {s2m.fid.nunique()}/60 (필지 내 구름 0%)")
    print(s2m.groupby(["sky_day", "s2_date", "tile"]).agg(필지=("fid", "count"), diff=("diff_days", "first"), 장면운량=("scene_cloud", "first"),
                                                         버퍼구름_평균=("buffer_bad_frac", "mean")).round(3))
    print(f"\n[PS 매칭] 필지 {pm.fid.nunique()}/60, clear==1")
    print("시각차(h) 요약:", pm.dt_hours.describe().round(1).to_dict())
    print("날짜차:", pm["diff"].value_counts().sort_index().to_dict())
    print("촬영 경계 IoU 최소:", round(pm.iou.min(), 2))


if __name__ == "__main__":
    main()
