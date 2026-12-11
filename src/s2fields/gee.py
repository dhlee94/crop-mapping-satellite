"""Sentinel-2 L2A 다운로드 + 필지 통계 (Google Earth Engine 버전).

사전 준비:
    pip install earthengine-api requests
    earthengine authenticate
    (비상업용 등록된 Cloud 프로젝트 ID 필요)

이미지 받기 (영역 bbox 크롭, 큰 영역은 자동 격자 분할):
    python -m s2fields.gee --project my-project-id \
        --geojson "data/raw/필지 지역_작물" --start 2026-06-01 --end 2026-08-31

필지 경계 미리보기 PNG: ... --preview (서버에서 렌더링, matplotlib 불필요)
필지 번호 래스터 추가:  ... --label   (field_ids 밴드 + <파일명>_fields.csv 번호표)
필지별로 따로 받기:    ... --per-field   (필지당 요청 1회 -> 필지가 많으면 매우 오래 걸림)
필지 밖 픽셀 마스킹:   ... --mask
필지별 통계 CSV만:     ... --stats-only   (서버에서 계산, 이미지 다운로드 없음)
    -> <파일명>_stats_10m.csv / _20m.csv / _60m.csv (12개 밴드, 면적 가중 평균,
       SCL 구름/그림자/눈 제외 후 재정규화, valid_frac = 유효 면적 비율)
이미지 + 통계:         ... --stats

bbox 직접 지정 (이미지만 가능):
    python -m s2fields.gee --project my-project-id --bbox 126.95 37.50 127.00 37.55 \
        --start 2025-06-01 --end 2025-08-31
"""
import argparse
import csv
import io
import math
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import ee
import requests

from .common import (add_common_args, run_all, uses_geojson_only_flags,
                     write_label_map, write_stats_csvs)

COLLECTION = "COPERNICUS/S2_SR_HARMONIZED"
MAX_BYTES = 30e6   # 요청당 목표 크기 (제한 50MB, 여유 확보)
BATCH = 300        # reduceRegions 한 번에 처리할 필지 수


def split_bbox(bbox, scale, n_bands):
    """예상 용량이 MAX_BYTES를 넘지 않도록 bbox를 (행, 열) 격자로 분할."""
    minx, miny, maxx, maxy = bbox
    mid_lat = math.radians((miny + maxy) / 2)
    w_m = (maxx - minx) * 111320 * math.cos(mid_lat)
    h_m = (maxy - miny) * 110540
    est = (w_m / scale) * (h_m / scale) * n_bands * 2
    n = max(1, math.ceil(math.sqrt(est / MAX_BYTES)))
    dx, dy = (maxx - minx) / n, (maxy - miny) / n
    return [(r, c, [minx + c * dx, miny + r * dy, minx + (c + 1) * dx, miny + (r + 1) * dy])
            for r in range(n) for c in range(n)]


def save_response(content, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    if content[:2] == b"PK":  # 다중 밴드는 zip으로 옴
        zipfile.ZipFile(io.BytesIO(content)).extractall(out_dir)
    else:
        (out_dir / "image.tif").write_bytes(content)


def download_images(img, bbox, args, scene_dir, fc):
    n_bands = len(args.bands)
    if fc is not None and args.mask:
        # 필지 안쪽만 남기고 나머지는 NoData(0)
        img = img.updateMask(ee.Image(0).byte().paint(fc, 1))
    if fc is not None and args.label:
        # 픽셀값 = 필지 번호(1..N), 필지 밖 0. 같은 격자라 <장면ID>.field_ids.tif로 함께 저장됨
        labels = ee.Image(0).int32().paint(fc, "idx").rename("field_ids")
        img = img.addBands(labels)
        n_bands += 2  # int32는 용량 2배
    parts = split_bbox(bbox, args.scale, n_bands)
    for r, c, sub in parts:
        dest = scene_dir / (f"part_{r}_{c}" if len(parts) > 1 else "")
        if dest.exists() and any(dest.glob("*.tif")):
            continue
        url = img.getDownloadURL({
            "region": ee.Geometry.Rectangle(sub), "scale": args.scale,
            "format": "GEO_TIFF", "crs": "EPSG:4326",
        })
        resp = requests.get(url, timeout=300)
        resp.raise_for_status()
        save_response(resp.content, dest)
    print(f"    이미지 저장 ({len(parts)}조각)")


def download_per_field(img, feats, args, scene_dir):
    """필지마다 자기 bbox만 요청해서 저장 (필지당 getDownloadURL 1회)."""
    saved = 0
    for i, ft in enumerate(feats):
        fid = ft["properties"].get("field_id", f"idx{i}")
        dest = scene_dir / str(fid)
        if dest.exists() and any(dest.glob("*.tif")):
            continue
        geom = ee.Geometry(ft["geometry"])
        im = img
        if args.mask:
            im = im.updateMask(ee.Image(0).byte().paint(ee.FeatureCollection([ee.Feature(geom)]), 1))
        region = geom.bounds(maxError=1)
        try:
            url = im.getDownloadURL({"region": region, "scale": args.scale,
                                     "format": "GEO_TIFF", "crs": "EPSG:4326"})
            resp = requests.get(url, timeout=300)
            resp.raise_for_status()
            save_response(resp.content, dest)
            saved += 1
        except Exception as e:  # 한 필지 실패로 전체가 멈추지 않게
            print(f"    {fid} 실패: {e}")
        if (i + 1) % 50 == 0:
            print(f"    {i + 1}/{len(feats)} 필지 진행")
    print(f"    필지별 저장: {saved}개")


def save_preview(img, fc, bbox, scene_dir, max_px=2048):
    """RGB 위에 필지 경계(노란선)를 그린 PNG를 서버에서 만들어 저장."""
    rgb = img.select(["B4", "B3", "B2"]).visualize(min=0, max=3000, gamma=1.3)
    edge = ee.Image().byte().paint(fc, 1, 1).visualize(palette=["FFFF00"], min=0, max=1)
    url = rgb.blend(edge).getThumbURL({
        "region": ee.Geometry.Rectangle(bbox), "dimensions": max_px, "format": "png"})
    resp = requests.get(url, timeout=300)
    resp.raise_for_status()
    scene_dir.mkdir(parents=True, exist_ok=True)
    (scene_dir / "preview.png").write_bytes(resp.content)
    print("    preview.png 저장")


# 해상도별 밴드 그룹 (GEE 밴드명). CSV에는 B2 -> B02 형태로 기록
GROUPS = [(10, ["B2", "B3", "B4", "B8"]),
          (20, ["B5", "B6", "B7", "B8A", "B11", "B12"]),
          (60, ["B1", "B9"])]
ALL_BANDS = [b for _, names in GROUPS for b in names]


def csv_band(b):
    return "B0" + b[1:] if len(b) == 2 else b


def field_stats(img, feats, args, sid, date, cloud):
    """해상도별 필지 통계를 서버(reduceRegions)에서 계산. 반환: {해상도: 행 목록}

    - reduceRegions의 mean은 픽셀-필지 겹침 면적 비율로 가중 평균 (필지가 걸친 픽셀 모두 사용)
    - SCL 무효 클래스는 mask 처리 -> 남은 유효 픽셀의 가중치 합으로 자동 재정규화
    - SCL(20m)은 각 그룹의 격자로 Nearest 리샘플링 (reproject 기본값)
    - valid_frac = 유효 픽셀 면적 / 필지 면적 (valid 밴드의 면적 가중 평균)
    """
    scl_ok = None
    if not args.no_scl:
        bad = img.select("SCL").remap(args.scl_bad, [1] * len(args.scl_bad), 0)
        scl_ok = bad.eq(0)
    out = {}
    for res, names in GROUPS:
        names = [b for b in names if b in args.stats_bands]
        if not names:
            continue
        ref = img.select(names[0]).projection()
        # S2_SR_HARMONIZED는 오프셋 보정 완료 -> /10000이 반사율
        stack = img.select(names).divide(10000)
        cols = list(names)
        if res == 10 and "B4" in names and "B8" in names:
            stack = stack.addBands(img.normalizedDifference(["B8", "B4"]).rename("ndvi"))
            cols.append("ndvi")
        valid = img.select(names[0]).mask()  # 영상 범위 안(1) / 밖(0)
        if scl_ok is not None:
            valid = valid.And(scl_ok.reproject(ref).unmask(0))  # nearest
        stack = stack.updateMask(valid).addBands(valid.rename("valid_frac"))

        extra = res <= 20  # median/std/p25/p75는 10m, 20m만
        stat_keys = ([("", "mean"), ("_median", "median"), ("_std", "stdDev"),
                      ("_p25", "p25"), ("_p75", "p75")] if extra else [("", "mean")])
        rows = []
        for i in range(0, len(feats), BATCH):
            chunk = []
            for j, ft in enumerate(feats[i:i + BATCH]):
                geom = ee.Geometry(ft["geometry"], None, False)
                chunk.append(ee.Feature(geom, {"idx": i + j, "area_m2": geom.area(1)}))
            if extra:  # 10m/20m: mean + median + std + 사분위(p25, p75). 출력명 <밴드>_<통계>
                reducer = (ee.Reducer.mean()
                           .combine(ee.Reducer.median(), sharedInputs=True)
                           .combine(ee.Reducer.stdDev(), sharedInputs=True)
                           .combine(ee.Reducer.percentile([25, 75]), sharedInputs=True))
            else:      # 60m: 평균만. 출력명 <밴드>
                reducer = ee.Reducer.mean()
            res_fc = stack.reduceRegions(collection=ee.FeatureCollection(chunk),
                                         reducer=reducer, scale=res,
                                         crs=ref.crs()).getInfo()
            for f in res_fc["features"]:
                p = f["properties"]
                src = feats[p["idx"]]["properties"]
                row = {"scene_id": sid, "date": date, "cloud_cover": cloud,
                       "field_id": src.get("field_id"), "region": src.get("region"),
                       "crop": src.get("crop"), "year_season": src.get("year_season")}
                for b in cols:
                    for suffix, key in stat_keys:
                        v = p.get(f"{b}_{key}" if extra else b)
                        row[csv_band(b) + suffix] = None if v is None else round(v, 5)
                vf = p.get("valid_frac_mean" if extra else "valid_frac")
                row["valid_frac"] = None if vf is None else round(vf, 3)
                row["area_px"] = round(p["area_m2"] / (res * res), 3)
                rows.append(row)
        out[res] = rows
    return out


def run(feats, bbox, args, out_dir, name):
    region = ee.Geometry.Rectangle(bbox)
    col = (ee.ImageCollection(COLLECTION)
           .filterBounds(region)
           .filterDate(args.start, args.end)
           .filter(ee.Filter.lt("CLOUDY_PIXEL_PERCENTAGE", args.max_cloud))
           .sort("CLOUDY_PIXEL_PERCENTAGE"))
    infos = col.limit(args.limit).toList(args.limit).map(
        lambda im: ee.Dictionary({
            "id": ee.Image(im).get("system:index"),
            "t": ee.Image(im).get("system:time_start"),
            "cloud": ee.Image(im).get("CLOUDY_PIXEL_PERCENTAGE")})).getInfo()
    if not infos:
        print("  조건에 맞는 장면이 없습니다.")
        return

    fc = None
    if args.mask or args.label or args.preview:
        fc = ee.FeatureCollection([ee.Feature(ee.Geometry(ft["geometry"]), {"idx": i + 1})
                                   for i, ft in enumerate(feats)])
    if args.label:  # 번호표: 래스터 값 -> field_id
        write_label_map(feats, out_dir, name)
    rows = {}
    for n_scene, info in enumerate(infos):
        sid = info["id"]
        date = datetime.fromtimestamp(info["t"] / 1000, timezone.utc).date().isoformat()
        cloud = round(info["cloud"], 1)
        print(f"  - {sid} ({date}, 구름 {cloud}%)")
        img = col.filter(ee.Filter.eq("system:index", sid)).first()
        # 이미지/미리보기는 구름 적은 상위 --image-limit개 장면만 (통계는 --limit개 전체)
        want_img = n_scene < args.image_limit
        if args.preview and want_img:
            save_preview(img, fc, bbox, Path(out_dir) / sid)
        if args.per_field and want_img:
            download_per_field(img.select(args.bands), feats, args, Path(out_dir) / sid)
        elif not args.stats_only and not args.per_field and want_img:
            download_images(img.select(args.bands), bbox, args, Path(out_dir) / sid, fc)
        if args.stats or args.stats_only:
            for res, rs in field_stats(img, feats, args, sid, date, cloud).items():
                rows.setdefault(res, []).extend(rs)

    # 장면 목록: 모든 장면을 기록 (valid_fields = 값이 있는 필지 수). 빈 행을 CSV에서 뺀 대신
    # "촬영은 됐지만 전부 가려짐"과 "장면 없음"을 여기서 구분한다.
    if rows:
        base = rows[min(rows)]
        scenes = {}
        for r in base:
            s = scenes.setdefault(r["scene_id"], {"scene_id": r["scene_id"], "date": r["date"],
                                                  "cloud_cover": r["cloud_cover"], "valid_fields": 0,
                                                  "n_fields": 0})
            s["n_fields"] += 1
            if r.get("valid_frac"):
                s["valid_fields"] += 1
        sp = Path(out_dir) / f"{name}_scenes.csv"
        sp.parent.mkdir(parents=True, exist_ok=True)
        with open(sp, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=["scene_id", "date", "cloud_cover", "valid_fields", "n_fields"])
            w.writeheader()
            w.writerows(sorted(scenes.values(), key=lambda s: (s["date"], s["scene_id"])))
        print(f"  장면 목록 저장: {sp} ({len(scenes)}장면)")

    kept = {}
    for res, rs in sorted(rows.items()):
        total = len(rs)
        rs = [r for r in rs if r.get("valid_frac")]  # valid_frac 0/빈값(전부 가려짐) 행 제외
        print(f"  {res}m: 빈 행 {total - len(rs)}개 제외")
        if rs:
            kept[res] = rs
    write_stats_csvs(kept, out_dir, name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", required=True, help="Earth Engine용 Cloud 프로젝트 ID")
    add_common_args(p)
    p.add_argument("--bands", nargs="+", default=["B2", "B3", "B4", "B8"])
    p.add_argument("--stats-bands", nargs="+", default=ALL_BANDS,
                   help="통계에 쓸 밴드 (기본: 12개 전부, 해상도별 CSV로 분리)")
    p.add_argument("--limit", type=int, default=3, help="영역당 처리할 장면 수 (통계 CSV에 들어가는 장면)")
    p.add_argument("--image-limit", type=int, default=3,
                   help="이미지/미리보기를 저장할 장면 수 (구름 적은 순 상위 N개, 기본 3)")
    p.add_argument("--scale", type=float, default=10, help="해상도(m)")
    p.add_argument("--out", default="data_gee")
    args = p.parse_args()

    if args.bbox and uses_geojson_only_flags(args):
        p.error("--mask/--stats/--label/--preview/--per-field는 --geojson과 함께 사용하세요")
    bad_names = set(args.stats_bands) - set(ALL_BANDS)
    if bad_names:
        p.error(f"알 수 없는 밴드: {sorted(bad_names)} (GEE 밴드명 사용: B2 B3 ... B8A B11 B12)")

    ee.Initialize(project=args.project)
    run_all(args, run)


if __name__ == "__main__":
    main()
