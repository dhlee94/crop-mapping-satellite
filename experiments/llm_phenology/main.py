"""llm_phenology 단일 진입점. 실제 로직은 모두 cropllm 패키지(라이브러리)에 있고 여기서는 인자만 받아 호출한다.

  python main.py demo --dry-run                                   # 한 필지 통합형 분석 (프롬프트만 출력)
  python main.py eval --models anthropic:claude-sonnet-5-5        # 통합형 모델 비교 (PlanetScope 입력)
  python main.py eval-s2 --indices ndvi ndre msavi --dry-run      # 통합형, Sentinel-2/융합 입력
  python main.py stage1 --indices ndvi ndre msavi --region 전남_해남군 --per-crop 5 --out stage1_haenam.json
  python main.py stage1 ... --style min --out stage1_min.json      # 1단계 출력 토큰 줄이기 (full | short | min)
  python main.py compare-stage1 full=stage1_a.json min=stage1_min.json
  python main.py stage2 --stage1 stage1_haenam.json --variant B D --out stage2_haenam.csv
  python main.py plot curves --stage1 stage1_haenam.json --crops 콩 벼 --out fig_curves.png
  python main.py plot eval                                        # 초기 평가 그래프
  python main.py separability --regions 전남_화순군 경기_연천군 경기_이천시

호출 비용이 드는 명령(eval, eval-s2, stage1, stage2, demo)은 먼저 --dry-run 으로 프롬프트 길이를 확인할 것.
--out 에 폴더 없이 파일명만 쓰면 results/ 에 저장된다.
"""
from __future__ import annotations
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RESULTS = PATHS.LLM_RESULTS
CROPS = ["콩", "벼", "마늘", "양파"]
SONNET, HAIKU = "anthropic:claude-sonnet-5-5", "anthropic:claude-haiku-5-5"


def out_path(p: str) -> Path:
    """폴더 없이 파일명만 주면 results/ 아래로."""
    p = Path(p)
    if p.parent == Path("."):
        RESULTS.mkdir(exist_ok=True)
        return RESULTS / p.name
    return p


# ------------------------------------------------------------------ 명령
def cmd_demo(a):
    from cropllm.demo import run_demo
    run_demo(a.field, a.year, a.data_crop, a.csv, a.dummy, a.dry_run, a.compare, a.provider, a.model)


def cmd_eval(a):
    from cropllm.evaluation import single
    df = single.run_eval(a.models, a.crops, a.extra)
    df.to_csv(out_path(a.out), index=False, encoding="utf-8-sig")
    if "correct" in df:
        print("\n", single.summarize(df).to_string())
    print("saved", out_path(a.out))


def cmd_eval_s2(a):
    from cropllm.evaluation import s2
    df = s2.run_eval_s2(a.indices, a.bands, a.models, a.crops, a.fusion, a.daily, not a.no_region, a.dry_run)
    if df is not None:
        df.to_csv(out_path(a.out), index=False, encoding="utf-8-sig")
        print("saved", out_path(a.out))


def cmd_stage1(a):
    from cropllm.evaluation import two_stage
    two_stage.extract_seasons(a.indices, a.bands, a.crops, a.per_crop, a.region, a.min_obs, a.seed, a.fusion, a.daily,
                              not a.no_region, a.model, a.dry_run, out_path(a.out), a.style, a.effort, a.obs_flag)


def cmd_stage2(a):
    from cropllm.evaluation import two_stage
    stage1 = out_path(a.stage1) if not Path(a.stage1).is_file() else a.stage1
    df = two_stage.classify_seasons(stage1, a.variant, a.model, a.dry_run, out_path(a.out), a.effort)
    if df is not None and "window_correct" in df:
        print(two_stage.summarize(df).to_string())


def cmd_compare_stage1(a):
    from cropllm.evaluation import two_stage
    paths = {}
    for item in a.files:
        name, _, p = item.partition("=")
        if not p:
            name, p = Path(item).stem, item
        paths[name] = out_path(p) if not Path(p).is_file() else p
    print(two_stage.compare_stage1(paths, base=a.base).to_string())


def cmd_errors(a):
    from cropllm.analysis import errors
    runs = {}
    for item in a.run:   # 이름=2단계CSV,1단계JSON
        name, _, rest = item.partition("=")
        csv, _, s1 = rest.partition(",")
        runs[name] = (out_path(csv) if not Path(csv).is_file() else csv, out_path(s1) if not Path(s1).is_file() else s1)
    d = errors.collect_runs(runs, a.variant)
    print(f"실행 {len(runs)}회, 행 {len(d)}, 오답 {int((~d.ok).sum())}\n")
    print("[오답 유형]\n", d[~d.ok].groupby(["truth", "kind"]).size().unstack(fill_value=0).to_string())
    print("\n[필지별 (오답 있는 필지)]\n", errors.field_table(d).query("wrong > 0").to_string(index=False))
    print("\n[확신도 구간별 정답률]\n", errors.confidence_table(d).to_string())


def cmd_plot(a):
    from cropllm.analysis import plots
    if a.what == "curves":
        if not a.stage1:
            raise SystemExit("plot curves 에는 --stage1 이 필요합니다")
        stage1 = out_path(a.stage1) if not Path(a.stage1).is_file() else a.stage1
        plots.plot_season_curves(stage1, a.crops, out_path(a.out), max_fields=a.max_fields)
    else:
        plots.plot_eval_figures(RESULTS)


def cmd_separability(a):
    from cropllm.analysis import separability as sp
    if a.mode == "bins":
        for reg in a.regions:
            t = sp.half_month_auc(reg, plot_out=str(out_path(f"fig_sep_{reg}.png")))
            print(sp.top_separating(t).round(2).to_string())
    else:
        bins, shape = sp.consistent_cues(a.regions)
        print("\n[7~10월 반월 중앙값, SWIR 제외, 지역 간 같은 방향]\n", bins.head(12).round(2).to_string())
        print("\n[곡선 모양 지표]\n", shape.head(14).round(2).to_string())


# ------------------------------------------------------------------ 인자
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="llm_phenology: 위성 시계열 -> LLM -> 생육 단계 + 작물 분류")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("demo", help="한 필지 통합형 분석")
    p.add_argument("--field"); p.add_argument("--year", type=int, default=2026)
    p.add_argument("--data-crop", default="콩"); p.add_argument("--csv")
    p.add_argument("--dummy", action="store_true"); p.add_argument("--dry-run", action="store_true")
    p.add_argument("--compare", action="store_true", help="기존 알고리즘(run_fields) 결과와 비교")
    p.add_argument("--model"); p.add_argument("--provider", choices=["gemini", "anthropic"])
    p.set_defaults(fn=cmd_demo)

    p = sub.add_parser("eval", help="통합형 모델 비교 (PlanetScope)")
    p.add_argument("--models", nargs="+", default=None, help="기본: haiku/sonnet/gemini flash/pro")
    p.add_argument("--crops", nargs="+", default=CROPS)
    p.add_argument("--extra", nargs="*", default=[], help="입력에 열로 추가할 지수 (예: ndvi pri)")
    p.add_argument("--out", default="eval_result.csv")
    p.set_defaults(fn=cmd_eval)

    p = sub.add_parser("eval-s2", help="통합형, Sentinel-2 / 융합 입력")
    p.add_argument("--indices", nargs="*", default=[]); p.add_argument("--bands", nargs="*", default=[])
    p.add_argument("--models", nargs="+", default=[SONNET]); p.add_argument("--crops", nargs="+", default=CROPS)
    p.add_argument("--fusion", action="store_true", help="PlanetScope+Sentinel-2 (--indices 는 양쪽 공통)")
    p.add_argument("--daily", action="store_true", help="fusion: Sentinel-2 를 일 단위로 보간")
    p.add_argument("--no-region", action="store_true")
    p.add_argument("--out", default="s2_result.csv"); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_eval_s2)

    p = sub.add_parser("stage1", help="2단계 파이프라인 1단계: 시즌 추출 (중간 모델)")
    p.add_argument("--indices", nargs="*", default=[]); p.add_argument("--bands", nargs="*", default=[])
    p.add_argument("--crops", nargs="+", default=CROPS)
    p.add_argument("--per-crop", type=int, default=1, help="작물당 필지 수 (1 이면 관측 최다 필지, 2 이상이면 무작위)")
    p.add_argument("--region", default=None, help="필지 ID 접두어로 지역 한정 (예: 전남_해남군)")
    p.add_argument("--min-obs", type=int, default=30); p.add_argument("--seed", type=int, default=0)
    p.add_argument("--fusion", action="store_true"); p.add_argument("--daily", action="store_true")
    p.add_argument("--no-region", action="store_true", help="프롬프트에서 지역 힌트 제외")
    p.add_argument("--model", default=SONNET)
    p.add_argument("--obs-flag", nargs="?", const="col", default=False, choices=["col", "zero"],
                   help="관측 공백에 행을 끼워 넣음. col: 빈 칸 + obs 열(1/0), zero: obs 열 없이 값을 0.000 으로 채움")
    p.add_argument("--style", default="full", choices=["full", "short", "min"],
                   help="출력 길이: full 기존 / short 서술 길이 제한 / min 날짜만 (토큰 절감 비교용)")
    p.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"],
                   help="Anthropic 사고량(output_config.effort). 낮출수록 사고 토큰이 줄지만 품질이 떨어질 수 있음")
    p.add_argument("--out", default="stage1_result.json"); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_stage1)

    p = sub.add_parser("compare-stage1", help="1단계 결과들 비교 (출력 토큰, 시즌 수, 기준 대비 날짜 차이)")
    p.add_argument("files", nargs="+", help="이름=파일 또는 파일 (results/ 기준). 첫 항목이 기준")
    p.add_argument("--base", default=None)
    p.set_defaults(fn=cmd_compare_stage1)

    p = sub.add_parser("stage2", help="2단계 파이프라인 2단계: 시즌별 작물 분류 (싼 모델)")
    p.add_argument("--stage1", required=True, help="stage1 결과 JSON (파일명만 주면 results/ 에서 찾음)")
    p.add_argument("--variant", nargs="+", default=["B"], choices=["A", "B", "C", "D"],
                   help="A 날짜+지역 / B +전체 시계열 / C +요약값 / D +여름 곡선 지표")
    p.add_argument("--model", default=HAIKU)
    p.add_argument("--effort", default=None, choices=["low", "medium", "high", "xhigh", "max"], help="Anthropic 사고량 (미검증)")
    p.add_argument("--out", default="stage2_result.csv"); p.add_argument("--dry-run", action="store_true")
    p.set_defaults(fn=cmd_stage2)

    p = sub.add_parser("errors", help="2단계 오답 원인 분석 (LLM 호출 없음)")
    p.add_argument("--run", nargs="+", required=True, help="이름=2단계결과.csv,1단계결과.json (같은 필지, 같은 변형)")
    p.add_argument("--variant", default="D")
    p.set_defaults(fn=cmd_errors)

    p = sub.add_parser("plot", help="그림")
    p.add_argument("what", choices=["curves", "eval"], help="curves: 1단계 시즌 구간 그림 / eval: 초기 평가 그래프")
    p.add_argument("--stage1"); p.add_argument("--crops", nargs="+", default=["콩", "벼"])
    p.add_argument("--max-fields", type=int, default=5); p.add_argument("--out", default="season_curves.png")
    p.set_defaults(fn=cmd_plot)

    p = sub.add_parser("separability", help="콩 vs 벼 구분 변수 탐색 (LLM 호출 없음)")
    p.add_argument("--regions", nargs="+", default=["전남_화순군", "경기_연천군", "경기_이천시"])
    p.add_argument("--mode", choices=["cues", "bins"], default="cues",
                   help="cues: 여러 지역에서 일관된 단서(SWIR 제외) / bins: 지역별 반월 AUC + 곡선 그림")
    p.set_defaults(fn=cmd_separability)
    return ap


def main(argv=None):
    a = build_parser().parse_args(argv)
    if a.cmd in ("stage1",) and not (a.indices or a.bands):
        build_parser().error("--indices 또는 --bands 필요")
    a.fn(a)


if __name__ == "__main__":
    main()
