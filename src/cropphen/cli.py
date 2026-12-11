"""명령줄 진입점.  cropphen <명령> ...   (또는 python -m cropphen <명령> ...)

  run      필지별 SOS/Peak/EOS 추출 -> outputs/crop_phenology/result_<작물>.csv
  plots    run 결과(CSV)로 지역별 그래프 + 전체 지역 비교
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import argparse
import sys
from pathlib import Path

import pandas as pd

from .phenology import PRESETS, role_indices
from .pipeline import load_obs, run_fields

OUTPUT_DIR = PATHS.CROPPHEN_OUTPUT
DEFAULT_FIELDS = str(PATHS.CLEANED_SOY_DIR)


def _add_data_args(p):
    p.add_argument("--data-crop", default="콩", help="data/interim/fusion/regions_<작물> 폴더 이름")
    p.add_argument("--csv", help="직접 지정할 timeseries_long.csv (기본: --data-crop 폴더)")
    p.add_argument("--region", default="all", help="지역 이름, 또는 all(전체)")
    p.add_argument("--year", type=int, default=2026)
    p.add_argument("--crop", default="soybean", choices=list(PRESETS), help="phenology 프리셋 이름")
    p.add_argument("--source", default="ps", help="ps | arps  (단계별 전담 지수: ps=MSAVI/NDRE/NDRE, arps=MSAVI/GNDVI/GNDVI)")
    p.add_argument("--fields-from", help="geojson 폴더: 이 폴더 파일들의 필지만 처리 (<지역>_<작물>.geojson, csv 모드)")


def _obs(a, n=0):
    return load_obs(a.source, csv=a.csv, data_crop=a.data_crop, region=None if a.region == "all" else a.region,
                    fields_from=a.fields_from, n=n)


def cmd_run(a):
    from .report import plot_field_grid
    obs = _obs(a, a.n)
    roles = role_indices(a.source)
    df, detail = run_fields(obs, a.year, a.crop, a.n)
    print(f"지수: SOS={roles['sos']}, Peak={roles['peak']}, EOS={roles['eos']}")
    print(f"필지 {obs['sos']['field_id'].nunique()}개 중 {a.year}년 관측 있는 {len(df)}개 처리\n")
    outdir = Path(a.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    name = a.out or f"result_{a.data_crop}"
    csv = outdir / f"{name}.csv"
    df.to_csv(csv, index=False, encoding="utf-8-sig")
    print(df.head(20).to_string(index=False) + ("\n..." if len(df) > 20 else ""))
    ok = int(df["Peak"].notna().sum()) if "Peak" in df else 0
    print(f"\n성공 {ok} / 전체 {len(df)}\nsaved {csv}")
    if a.plot or len(detail) <= 16:
        png = outdir / f"{name}.png"
        plot_field_grid(detail, roles).savefig(png, dpi=110)
        print(f"saved {png}")


def cmd_plots(a):
    from .report import plot_regions
    res = pd.read_csv(a.result, encoding="utf-8-sig")
    obs = _obs(a)
    paths = plot_regions(res, obs, a.out_dir, a.year, a.crop, a.source)
    print(f"{len(paths)}개 저장 -> {a.out_dir}")



def build_parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="필지별 SOS/Peak/EOS 추출")
    _add_data_args(p)
    p.add_argument("--n", type=int, default=0, help="관측 수 많은 순으로 N개 필지 (0=전체)")
    p.add_argument("--out", help="출력 파일 접두사 (기본: result_<작물>)")
    p.add_argument("--outdir", default=str(OUTPUT_DIR), help="출력 폴더 (기본: outputs/crop_phenology)")
    p.add_argument("--plot", action="store_true", help="필지별 그래프 저장 (기본: 필지 16개 이하일 때만)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("plots", help="지역별 그래프")
    _add_data_args(p)
    p.add_argument("--result", default=str(OUTPUT_DIR / "result_cleaned_soy.csv"), help="run 결과 CSV")
    p.add_argument("--out-dir", default=str(OUTPUT_DIR / "regions_cleaned_soy"))
    p.set_defaults(func=cmd_plots, fields_from=DEFAULT_FIELDS)

    return ap


def main(argv=None):
    sys.stdout.reconfigure(encoding="utf-8")
    a = build_parser().parse_args(argv)
    a.func(a)
