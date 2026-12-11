"""팜맵 2025/2026 -> 분석 대상 필지 (안성 서운, 해남 산이) 정리.

- 2025·2026 모두에 있는 UID 만 (2026 에서 UID 가 중복된 필지는 1:1 매칭이 안 되므로 제외)
- 양 연도 모두 클래스가 논/밭인 필지만
- 연도별로 그 해 DB 의 폴리곤/라벨을 그대로 사용 (s2-gee 입력용 geojson + 메타 CSV)

출력 (OUT_DIR):
  aoi_<region>_<year>.geojson   properties: field_id, region, crop(=논/밭), year_season
  farmmap_fields_meta.csv       필지별 메타 (면적, 2025/2026 라벨, 변경 여부, 판독영상 등)

실행: python experiments/farmmap/scripts/prep_farmmap.py [--farmmap DIR] [--out DIR]
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

REGIONS = {"anseong_seoun": "안성 서운", "haenam_sani": "해남 산이"}
KEEP = ("논", "밭")


def read_db(path):
    with open(path, encoding="utf-8") as f:
        feats = json.load(f)["features"]
    for ft in feats:  # 2026 파일은 컬럼명이 대문자 -> 소문자로 통일
        ft["properties"] = {k.lower(): v for k, v in ft["properties"].items()}
    return feats


def find(farmmap, year, reg):
    pat = f"farmmap{year}*{reg}*.geojson"
    hits = sorted(Path(farmmap).glob(pat))
    if not hits:
        raise FileNotFoundError(pat)
    return hits[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--farmmap", default=str(PATHS.FARMMAP_RAW))
    ap.add_argument("--out", default=str(PATHS.FARMMAP_WORK))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = []
    for reg, reg_kr in REGIONS.items():
        f25, f26 = read_db(find(a.farmmap, 2025, reg)), read_db(find(a.farmmap, 2026, reg))
        cnt26 = Counter(f["properties"]["uid"] for f in f26)
        d25 = {f["properties"]["uid"]: f for f in f25}
        d26 = {f["properties"]["uid"]: f for f in f26 if cnt26[f["properties"]["uid"]] == 1}
        uids = sorted(u for u in set(d25) & set(d26)
                      if d25[u]["properties"]["clsf_nm"] in KEEP and d26[u]["properties"]["clsf_nm"] in KEEP)
        print(f"{reg_kr}: 2025 {len(f25)} / 2026 {len(f26)} -> 분석 대상 {len(uids)}")
        for year, d in ((2025, d25), (2026, d26)):
            feats = []
            for u in uids:
                p = d[u]["properties"]
                feats.append({"type": "Feature",
                              "properties": {"field_id": u, "region": reg_kr, "crop": p["clsf_nm"],
                                             "year_season": f"{year}_5-10"},
                              "geometry": d[u]["geometry"]})
            path = out / f"aoi_{reg}_{year}.geojson"
            with open(path, "w", encoding="utf-8") as f:
                json.dump({"type": "FeatureCollection", "name": path.stem, "features": feats}, f, ensure_ascii=False)
        for u in uids:
            p25, p26 = d25[u]["properties"], d26[u]["properties"]
            meta.append({"field_id": u, "region": reg_kr,
                         "label_2025": p25["clsf_nm"], "label_2026": p26["clsf_nm"],
                         "label_changed": int(p25["clsf_nm"] != p26["clsf_nm"]),
                         "area_2025_m2": round(p25["area"], 2), "area_2026_m2": round(p26["area"], 2),
                         "flight_2025_db": p25.get("flight_ymd"), "flight_2026_db": p26.get("flight_ymd"),
                         "updt_tp_2026": p26.get("updt_tp_nm"), "chg_rsn_2026": p26.get("chg_rsn_nm")})
    with open(out / "farmmap_fields_meta.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    print("저장:", out)


if __name__ == "__main__":
    main()
