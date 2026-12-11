"""Sentinel-2 L2A 다운로드 + 필지 통계 (Microsoft Planetary Computer STAC, 계정/키 불필요).

이미지 받기 (영역 bbox 크롭):
    python -m s2fields.stac --geojson "data/raw/필지 지역_작물" --start 2026-06-01 --end 2026-08-31

필지 밖 픽셀을 0(NoData)으로 마스킹해서 받기:
    ... --mask

내 필지 위치 표시 (영역 이미지는 그대로 저장):
    ... --label      필지 번호 래스터(field_ids.tif) + 번호표 CSV(<파일명>_fields.csv)
    ... --preview    RGB 위에 필지 경계를 그린 PNG(preview.png, matplotlib 필요)

필지별로 따로 크롭해서 받기 (필지마다 멀티밴드 GeoTIFF 1개):
    ... --per-field            (필지 밖은 0으로 마스킹하려면 --mask 추가)

필지별 통계(CSV)만 받기 (이미지 저장 안 함). 해상도별로 CSV가 나뉜다
(<파일명>_stats_10m.csv / _20m.csv / _60m.csv). 값은 필지-픽셀 겹침 면적 가중 평균이며,
SCL(구름/그림자/눈 등) 픽셀은 제외하고 유효 가중치 합으로 재정규화한다 (valid_frac 컬럼에 유효 비율):
    ... --stats-only

이미지 + 통계 둘 다:
    ... --stats

bbox 직접 지정 (이미지만 가능):
    python -m s2fields.stac --bbox 126.9 37.4 127.1 37.6 --start 2025-06-01 --end 2025-08-31
"""
import argparse
from pathlib import Path

import numpy as np
import planetary_computer as pc
import rasterio
from pystac_client import Client
from rasterio import Affine
from rasterio.features import bounds as geom_bounds, rasterize
from rasterio.warp import Resampling, reproject, transform_bounds, transform_geom
from rasterio.windows import from_bounds

from .common import (add_common_args, run_all, uses_geojson_only_flags,
                     write_label_map, write_stats_csvs)

STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"


def search(bbox, start, end, max_cloud, limit):
    catalog = Client.open(STAC_URL, modifier=pc.sign_inplace)
    result = catalog.search(
        collections=[COLLECTION],
        bbox=bbox,
        datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    items = sorted(result.items(), key=lambda i: i.properties["eo:cloud_cover"])
    return items[:limit]


def read_band(href, bbox):
    """밴드를 bbox 영역만 읽어 (data, profile) 반환. bbox=None이면 전체."""
    with rasterio.open(href) as src:
        if bbox:
            native = transform_bounds("EPSG:4326", src.crs, *bbox)
            window = from_bounds(*native, transform=src.transform).round_offsets().round_lengths()
        else:
            window = None
        # boundless: 타일 가장자리에 걸친 영역도 shape/transform이 어긋나지 않게 0으로 채움
        data = src.read(1, window=window, boundless=bool(window), fill_value=0)
        profile = src.profile.copy()
        profile.update(
            height=data.shape[0], width=data.shape[1],
            transform=src.window_transform(window) if window else src.transform,
            compress="deflate",
        )
    return data, profile


def field_labels(feats, profile, cache):
    """필지별 번호(1..N) 래스터. 필지 밖은 0. 같은 격자면 재사용."""
    # 10m보다 거친 밴드(20/60m)는 필지와 조금이라도 겹치는 픽셀 사용 (작은 필지가 비지 않게)
    coarse = abs(profile["transform"].a) > 10.5
    key = (profile["height"], profile["width"], tuple(profile["transform"]), coarse)
    if key not in cache:
        crs = profile["crs"]
        shapes = [(transform_geom("EPSG:4326", crs, ft["geometry"]), i + 1) for i, ft in enumerate(feats)]
        cache[key] = rasterize(shapes, out_shape=(profile["height"], profile["width"]),
                               transform=profile["transform"], fill=0, dtype="int32",
                               all_touched=coarse)
    return cache[key]


def field_coverage(feats, profile, cache):
    """필지별 (r0, c0, r1, c1, cov). cov[r, c] = 해당 픽셀 면적 중 필지가 차지하는 비율(0~1).

    필지 bbox 주변 작은 창만 서브픽셀(약 2.5m)로 래스터화해서 면적비를 계산한다.
    -> 픽셀 중심이 필지 밖이어도, 필지가 조금이라도 걸친 픽셀은 모두 가중치를 받는다.
    """
    T, crs = profile["transform"], profile["crs"]
    key = ("cov", profile["height"], profile["width"], tuple(T))
    if key in cache:
        return cache[key]
    gkey = ("geoms", str(crs))
    if gkey not in cache:
        cache[gkey] = [transform_geom("EPSG:4326", crs, ft["geometry"]) for ft in feats]
    k = max(1, int(np.ceil(abs(T.a) / 2.5)))
    H, W = profile["height"], profile["width"]
    out = []
    for g in cache[gkey]:
        w = from_bounds(*geom_bounds(g), transform=T)
        r0 = max(int(np.floor(w.row_off)) - 1, 0)
        c0 = max(int(np.floor(w.col_off)) - 1, 0)
        r1 = min(int(np.ceil(w.row_off + w.height)) + 1, H)
        c1 = min(int(np.ceil(w.col_off + w.width)) + 1, W)
        if r1 <= r0 or c1 <= c0:
            out.append(None)
            continue
        h, wd = r1 - r0, c1 - c0
        sub = T * Affine.translation(c0, r0) * Affine.scale(1 / k)
        m = rasterize([(g, 1)], out_shape=(h * k, wd * k), transform=sub, fill=0, dtype="uint8")
        cov = m.reshape(h, k, wd, k).mean(axis=(1, 3))
        out.append((r0, c0, r1, c1, cov))
    cache[key] = out
    return out


def weighted_mean(vals, ok, cov):
    """면적 가중 평균 (유효 픽셀만, 가중치 합으로 재정규화).

    반환: (평균, 겹친 유효 픽셀 수, valid_frac)
    valid_frac = 유효 픽셀이 차지하는 필지 면적 / 전체 필지 면적 (1이면 전부 유효)
    """
    w = cov * ok
    sw, total = w.sum(), cov.sum()
    mean = float((w * vals).sum() / sw) if sw > 0 else None
    return mean, int(((cov > 0) & ok).sum()), (float(sw / total) if total > 0 else None)


def scl_bad_on_grid(arrays, profile, bad_classes, cache):
    """SCL(20m)을 해당 밴드 격자로 Nearest 리샘플링해서 '무효 픽셀' 불리언 배열 반환."""
    T = profile["transform"]
    key = ("scl", profile["height"], profile["width"], tuple(T))
    if key not in cache:
        scl, sp = arrays["SCL"][0], arrays["SCL"][2]
        dst = np.zeros((profile["height"], profile["width"]), dtype=scl.dtype)  # 0 = 무효
        reproject(source=scl, destination=dst,
                  src_transform=sp["transform"], src_crs=sp["crs"],
                  dst_transform=T, dst_crs=profile["crs"], resampling=Resampling.nearest)
        cache[key] = np.isin(dst, bad_classes)
    return cache[key]


def save_per_field(feats, arrays, args, scene_dir):
    """필지마다 bbox로 크롭한 멀티밴드 GeoTIFF 저장 (--mask면 필지 밖 0)."""
    names = [b for b in args.bands if b in arrays]
    if not names:
        return
    shape = arrays[names[0]][0].shape
    names = [b for b in names if arrays[b][0].shape == shape]  # 같은 격자(해상도)만
    labels, profile = arrays[names[0]][1], arrays[names[0]][2]
    T, crs = profile["transform"], profile["crs"]
    scene_dir.mkdir(parents=True, exist_ok=True)
    saved = 0
    for i, ft in enumerate(feats):
        fid = ft["properties"].get("field_id", f"idx{i}")
        out_path = scene_dir / f"{fid}.tif"
        if out_path.exists():
            continue
        b = geom_bounds(transform_geom("EPSG:4326", crs, ft["geometry"]))
        w = from_bounds(*b, transform=T)
        r0 = max(int(np.floor(w.row_off)) - 1, 0)
        c0 = max(int(np.floor(w.col_off)) - 1, 0)
        r1 = min(int(np.ceil(w.row_off + w.height)) + 1, shape[0])
        c1 = min(int(np.ceil(w.col_off + w.width)) + 1, shape[1])
        if r1 <= r0 or c1 <= c0:
            continue
        stack = np.stack([arrays[n][0][r0:r1, c0:c1] for n in names])
        if args.mask:
            stack[:, labels[r0:r1, c0:c1] != i + 1] = 0
        prof = profile.copy()
        prof.update(count=len(names), height=r1 - r0, width=c1 - c0,
                    transform=T * Affine.translation(c0, r0))
        if args.mask:
            prof["nodata"] = 0
        with rasterio.open(out_path, "w", **prof) as dst:
            dst.write(stack)
            for k, n in enumerate(names, 1):
                dst.set_band_description(k, n)
        saved += 1
    print(f"    필지별 저장: {saved}개 ({','.join(names)})")


def save_label_raster(arrays, scene_dir):
    _, labels, profile = next(iter(arrays.values()))
    prof = profile.copy()
    prof.update(count=1, dtype="int32", nodata=0)
    scene_dir.mkdir(parents=True, exist_ok=True)
    with rasterio.open(scene_dir / "field_ids.tif", "w", **prof) as dst:
        dst.write(labels.astype("int32"), 1)
    print("    field_ids.tif 저장")


def save_preview(feats, arrays, scene_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if not all(b in arrays for b in ("B04", "B03", "B02")):
        print("    preview: B02/B03/B04 필요")
        return
    rgb = np.dstack([arrays[b][0].astype("float64") for b in ("B04", "B03", "B02")])
    for k in range(3):
        v = rgb[..., k][rgb[..., k] > 0]
        lo, hi = np.percentile(v, (2, 98)) if v.size else (0, 1)
        rgb[..., k] = np.clip((rgb[..., k] - lo) / max(hi - lo, 1e-9), 0, 1)
    profile = arrays["B04"][2]
    inv, crs = ~profile["transform"], profile["crs"]
    h, w = rgb.shape[:2]
    fig, ax = plt.subplots(figsize=(14, 14 * h / w))
    ax.imshow(rgb)

    def rings(geom):
        polys = [geom["coordinates"]] if geom["type"] == "Polygon" else geom["coordinates"]
        for poly in polys:
            for ring in poly:
                yield ring

    for ft in feats:
        g = transform_geom("EPSG:4326", crs, ft["geometry"])
        for ring in rings(g):
            pts = np.array([inv * (x, y) for x, y in ring])
            ax.plot(pts[:, 0] - 0.5, pts[:, 1] - 0.5, color="yellow", linewidth=0.8)
    ax.set_axis_off()
    fig.savefig(scene_dir / "preview.png", dpi=150, bbox_inches="tight")
    plt.close(fig)
    print("    preview.png 저장")


def process_scene(item, feats, args, bbox, scene_dir, rows):
    need_geo = args.mask or args.stats or args.stats_only or args.per_field or args.label or args.preview
    extra = (["B04", "B08"] if (args.stats or args.stats_only) else []) +             (["B02", "B03", "B04"] if args.preview else [])
    use_scl = (args.stats or args.stats_only) and not args.no_scl
    bands = list(dict.fromkeys(args.bands + extra + (["SCL"] if use_scl else [])))
    cache, arrays = {}, {}
    # Processing baseline >= 04.00 이후 DN에 +1000 오프셋이 있음 (반사율 = (DN-1000)/10000)
    pb = item.properties.get("s2:processing_baseline", "04.00")
    offset = -1000 if float(pb) >= 4.0 else 0

    for band in bands:
        if band not in item.assets:
            print(f"    {band}: 없음, 건너뜀")
            continue
        out_path = scene_dir / f"{band}.tif"
        want_img = band in args.bands and not args.stats_only and not args.per_field
        if want_img and out_path.exists() and not (args.stats or args.stats_only):
            continue
        data, profile = read_band(item.assets[band].href, None if args.full else bbox)
        need_labels = args.mask or args.label or args.preview or args.per_field
        labels = field_labels(feats, profile, cache) if need_labels else None
        if need_geo:
            arrays[band] = (data, labels, profile)
        if want_img:
            out = data.copy()
            if args.mask:
                out[labels == 0] = 0
                profile["nodata"] = 0  # 0을 NoData로 선언 -> GIS에서 투명 처리
            scene_dir.mkdir(parents=True, exist_ok=True)
            with rasterio.open(out_path, "w", **profile) as dst:
                dst.write(out, 1)
            print(f"    {band}: 저장")

    if arrays and args.label:
        save_label_raster(arrays, scene_dir)
    if arrays and args.preview:
        save_preview(feats, arrays, scene_dir)
    if args.per_field:
        save_per_field(feats, arrays, args, scene_dir)
    if not (args.stats or args.stats_only):
        return
    # 해상도(10/20/60m)별로 테이블 분리. 필지-픽셀 면적비 가중 평균.
    res_rows = {}
    base = {"scene_id": item.id, "date": item.datetime.date().isoformat(),
            "cloud_cover": round(item.properties["eo:cloud_cover"], 1)}

    def refl(a):
        return (a.astype("float64") + offset) / 10000

    use_scl = use_scl and "SCL" in arrays
    if not use_scl and not args.no_scl:
        print("    SCL 없음 -> 구름 마스킹 없이 계산")

    def bad_mask(profile, shape):
        if not use_scl:
            return np.zeros(shape, dtype=bool)
        return scl_bad_on_grid(arrays, profile, args.scl_bad, cache)

    groups = {}
    for band, (data, _, profile) in arrays.items():
        if band in args.bands:
            groups.setdefault(int(round(abs(profile["transform"].a))), []).append(band)
    for res, names in sorted(groups.items()):
        profile = arrays[names[0]][2]
        covs = field_coverage(feats, profile, cache)
        rows_g = res_rows.setdefault(res, [])
        for i, ft in enumerate(feats):
            p = ft["properties"]
            row = dict(base, field_id=p.get("field_id"), region=p.get("region"),
                       crop=p.get("crop"), year_season=p.get("year_season"))
            c = covs[i]
            n_touch, area, vfrac = 0, 0.0, None
            for k, band in enumerate(names):
                if c is None:
                    row[band] = None
                    continue
                r0, c0, r1, c1, cov = c
                d = arrays[band][0][r0:r1, c0:c1]
                bad = bad_mask(arrays[band][2], arrays[band][0].shape)[r0:r1, c0:c1]
                m, nt, vf = weighted_mean(refl(d), (d > 0) & ~bad, cov)
                row[band] = None if m is None else round(m, 5)
                area = float(cov.sum())
                if k == 0:  # n_pixels / valid_frac는 그룹 첫 밴드 기준
                    n_touch, vfrac = nt, vf
            if res == 10 and c is not None and "B04" in arrays and "B08" in arrays:
                r0, c0, r1, c1, cov = c
                rd, nd = arrays["B04"][0][r0:r1, c0:c1], arrays["B08"][0][r0:r1, c0:c1]
                red, nir = refl(rd), refl(nd)
                bad = bad_mask(arrays["B04"][2], arrays["B04"][0].shape)[r0:r1, c0:c1]
                ok = (rd > 0) & (nd > 0) & ((red + nir) != 0) & ~bad
                nd_v = np.where(ok, (nir - red) / np.where(ok, red + nir, 1), 0)
                m, _, _ = weighted_mean(nd_v, ok, cov)
                row["ndvi"] = None if m is None else round(m, 5)
            elif res == 10:
                row["ndvi"] = None
            row["n_pixels"] = n_touch   # 필지와 겹치는 유효 픽셀 수
            row["valid_frac"] = None if vfrac is None else round(vfrac, 3)  # 유효 면적 비율 (SCL 반영)
            row["area_px"] = round(area, 3)  # 필지 면적 (해당 해상도 픽셀 단위)
            rows_g.append(row)
    for res, r in res_rows.items():
        rows.setdefault(res, []).extend(r)


def run(feats, bbox, args, out_dir, name):
    items = search(bbox, args.start, args.end, args.max_cloud, args.limit)
    if not items:
        print("  조건에 맞는 장면이 없습니다.")
        return
    if args.label:  # 번호표: 래스터 값 -> field_id
        write_label_map(feats, out_dir, name)
    rows = {}
    for item in items:
        print(f"  - {item.id} (구름 {item.properties['eo:cloud_cover']:.1f}%)")
        process_scene(item, feats, args, bbox, Path(out_dir) / item.id, rows)
    write_stats_csvs(rows, out_dir, name)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_common_args(p)
    p.add_argument("--bands", nargs="+", default=["B02", "B03", "B04", "B08"])
    p.add_argument("--limit", type=int, default=3, help="영역당 받을 장면 수 (구름 적은 순)")
    p.add_argument("--full", action="store_true", help="bbox로 자르지 않고 전체 타일 다운로드")
    p.add_argument("--out", default="data")
    args = p.parse_args()

    if args.bbox and uses_geojson_only_flags(args):
        p.error("--mask/--stats/--label/--preview는 --geojson과 함께 사용하세요")
    if args.full and uses_geojson_only_flags(args):
        p.error("--full은 --mask/--stats와 함께 쓸 수 없습니다")
    run_all(args, run)


if __name__ == "__main__":
    main()
