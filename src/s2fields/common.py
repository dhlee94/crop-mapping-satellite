"""stac / gee 가 공유하는 부분: geojson 읽기, CSV 쓰기, 공통 CLI 인자, 지역별 실행 루프."""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Callable, Iterable

SCL_BAD_DEFAULT = [0, 1, 3, 8, 9, 10, 11]
IMAGE_FLAGS = ("mask", "stats", "stats_only", "per_field", "label", "preview")


def load_geojson(path):
    """geojson -> (features, [minlon, minlat, maxlon, maxlat]) (bbox 는 약 200m 여유 포함)."""
    with open(path, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    xs, ys = [], []

    def walk(c):
        if isinstance(c[0], (int, float)):
            xs.append(c[0]); ys.append(c[1])
        else:
            for x in c:
                walk(x)

    for ft in feats:
        walk(ft["geometry"]["coordinates"])
    pad = 0.002
    return feats, [min(xs) - pad, min(ys) - pad, max(xs) + pad, max(ys) + pad]


def row_sort_key(row):
    """정렬: 지역 -> 작물 -> 필지ID(숫자는 자연 정렬) -> 날짜 -> 장면ID."""
    nat = re.sub(r"\d+", lambda m: m.group().zfill(10), str(row.get("field_id") or ""))
    return (str(row.get("region") or ""), str(row.get("crop") or ""), nat,
            str(row.get("date") or ""), str(row.get("scene_id") or ""))


def write_label_map(feats, out_dir, name) -> Path:
    """번호표 CSV: 래스터 값(1부터) -> field_id / region / crop."""
    path = Path(out_dir) / f"{name}_fields.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["raster_value", "field_id", "region", "crop"])
        for i, ft in enumerate(feats):
            p = ft["properties"]
            w.writerow([i + 1, p.get("field_id"), p.get("region"), p.get("crop")])
    return path


def write_stats_csvs(rows_by_res: dict, out_dir, name) -> list[Path]:
    """해상도별 통계 행 -> <name>_stats_<res>m.csv (row_sort_key 로 정렬)."""
    paths = []
    for res, rs in sorted(rows_by_res.items()):
        rs.sort(key=row_sort_key)
        path = Path(out_dir) / f"{name}_stats_{res}m.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.DictWriter(f, fieldnames=list(rs[0]))
            w.writeheader()
            w.writerows(rs)
        print(f"  통계 저장: {path} ({len(rs)}행)")
        paths.append(path)
    return paths


def geojson_files(paths: Iterable[str]) -> list[Path]:
    """파일 또는 폴더(*.geojson) 목록을 파일 목록으로."""
    files: list[Path] = []
    for g in paths:
        gp = Path(g)
        files += sorted(gp.glob("*.geojson")) if gp.is_dir() else [gp]
    return files


def add_common_args(p) -> None:
    """두 수집기가 같은 뜻으로 쓰는 인자."""
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--bbox", nargs=4, type=float, metavar=("MINLON", "MINLAT", "MAXLON", "MAXLAT"))
    g.add_argument("--geojson", nargs="+", help="GeoJSON 파일 또는 폴더 (파일별로 영역 bbox 계산)")
    p.add_argument("--start", required=True, help="YYYY-MM-DD")
    p.add_argument("--end", required=True, help="YYYY-MM-DD")
    p.add_argument("--max-cloud", type=float, default=20, help="최대 구름량 %% (기본 20)")
    p.add_argument("--scl-bad", nargs="+", type=int, default=SCL_BAD_DEFAULT,
                   help="통계에서 제외할 SCL 클래스 (기본: 0 NoData,1 포화,3 그림자,8/9 구름,10 얇은구름,11 눈)")
    p.add_argument("--no-scl", action="store_true", help="SCL 구름 마스킹 끄기")
    p.add_argument("--mask", action="store_true", help="필지 밖 픽셀을 NoData 로 마스킹")
    p.add_argument("--label", action="store_true", help="필지 번호 래스터 + 번호표 CSV 저장")
    p.add_argument("--preview", action="store_true", help="필지 경계를 그린 RGB 미리보기 PNG 저장")
    p.add_argument("--per-field", action="store_true", help="필지마다 따로 저장 (영역 전체 이미지는 저장 안 함)")
    p.add_argument("--stats", action="store_true", help="이미지 + 필지별 통계 CSV")
    p.add_argument("--stats-only", action="store_true", help="필지별 통계 CSV만 (이미지 저장 안 함)")


def uses_geojson_only_flags(args) -> bool:
    return any(getattr(args, k) for k in IMAGE_FLAGS)


def run_all(args, run: Callable) -> None:
    """--bbox 면 한 번, --geojson 이면 파일마다 run(feats, bbox, args, out_dir, name) 호출."""
    if args.bbox:
        run([], args.bbox, args, args.out, "bbox")
        return
    files = geojson_files(args.geojson)
    for i, f in enumerate(files, 1):
        feats, bbox = load_geojson(f)
        print(f"[{i}/{len(files)}] {f.stem} (필지 {len(feats)}개)")
        run(feats, bbox, args, Path(args.out) / f.stem, f.stem)
