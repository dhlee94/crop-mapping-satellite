"""Boruta + TreeSHAP + 묶음 중요도 + 제거 실험을 한 번에 실행.

예)  python experiments/feature_analysis/run_all.py --strategy iqm_full
     python experiments/feature_analysis/run_all.py --strategy iqm_full --dist          # std/q25/q75 포함 1,040개
     python experiments/feature_analysis/run_all.py --strategy iqm_full --quick         # 동작 확인용 (작게)

단계
  1) feature 행렬 로딩 (scripts 의 XGBoost 실험과 같은 정의)
  2) TreeSHAP  - 검증 fold 에서만 계산: random 5-fold, (선택) 벼·콩 지역 단위(leave-one-region-out)
  3) Boruta    - 그림자 변수 방식(XGBoost)
  4) 묶음 중요도 - 지수 / 계절 / 통계 종류 / 구간별 합계
  5) 제거 실험 + 부분집합 재학습(Boruta 채택 변수만)
출력: outputs/feature_analysis/<strategy>_<base|dist>[tag]/
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ablation  # noqa: E402
import boruta_xgb  # noqa: E402
import data  # noqa: E402
import groups  # noqa: E402
import plots  # noqa: E402
import treeshap  # noqa: E402


def save(df, path):
    df.to_csv(path, encoding="utf-8-sig")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strategy", default="iqm_full", choices=list(data.SET_OF))
    ap.add_argument("--dist", action="store_true", help="std / q25 / q75 feature 포함")
    ap.add_argument("--tag", default="")
    ap.add_argument("--boruta-iter", type=int, default=60)
    ap.add_argument("--boruta-importance", default="gain", choices=["gain", "shap"])
    ap.add_argument("--boruta-perc", type=float, default=95)
    ap.add_argument("--n-estimators", type=int, default=200)
    ap.add_argument("--ablation-seeds", type=int, default=2)
    ap.add_argument("--skip-boruta", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--skip-region", action="store_true")
    ap.add_argument("--n-jobs", type=int, default=-1)
    ap.add_argument("--quick", action="store_true", help="동작 확인용: 반복·트리 수를 크게 줄인다")
    a = ap.parse_args()
    if a.quick:
        a.boruta_iter, a.n_estimators, a.ablation_seeds = 4, 40, 1

    out = data.PATHS.FEATURE_OUT / f"{a.strategy}_{'dist' if a.dist else 'base'}{a.tag}{'_quick' if a.quick else ''}"
    out.mkdir(parents=True, exist_ok=True)
    plots.style()
    t00 = time.time()

    X, y, region = data.load_matrix(a.strategy, a.dist)
    table = groups.group_table(X.columns)
    print(f"[1] 전략 {a.strategy} | 필지 {len(X)} | feature {X.shape[1]} | 작물 {y.value_counts().to_dict()} | "
          f"결측률 {X.isna().mean().mean():.1%}", flush=True)
    save(table, out / "feature_table.csv")

    # ---- 2) TreeSHAP (random 5-fold, 검증 fold 만) ----------------------------------
    t0 = time.time()
    shap, classes, fold_id = treeshap.oof_shap(X, y, mode="random", n_estimators=a.n_estimators, n_jobs=a.n_jobs)
    overall, per_class = treeshap.importance_tables(shap, classes, list(X.columns))
    save(per_class.assign(overall=overall.loc[per_class.index]), out / "shap_by_feature.csv")
    stab = treeshap.fold_stability(shap, fold_id, list(X.columns))
    save(stab.loc[overall.index], out / "shap_fold_stability.csv")
    print(f"[2] TreeSHAP(random 5-fold) 완료 {time.time() - t0:.0f}s | fold 간 순위 Spearman 평균 "
          f"{stab.attrs['fold_spearman_mean']:.3f}", flush=True)
    print("    상위 10:", ", ".join(overall.index[:10]), flush=True)

    gtabs = {}
    for dim, label in [("index", "지수"), ("season", "계절"), ("stat", "통계 종류")]:
        g = groups.aggregate(overall, dim, table)
        if dim == "season":
            g = g.reindex([s for s in groups.SEASON_ORDER if s in g.index])
        if dim == "stat":
            g = g.reindex([s for s in groups.STAT_ORDER if s in g.index])
        if dim == "stat" and len(g) < 2:
            continue
        gtabs[label] = g
        g.rename("sum_mean_abs_shap").to_csv(out / f"shap_group_{dim}.csv", encoding="utf-8-sig")
    bins = overall.groupby(table.loc[overall.index, "bin_label"]).sum()
    save(bins.rename("sum_mean_abs_shap").to_frame(), out / "shap_group_bin.csv")

    plots.fig_top_features(per_class, out / "fig_shap_top_features.png", 25,
                           f"TreeSHAP 상위 25 변수 — {a.strategy}{' + 분포통계' if a.dist else ''} (검증 fold)")
    plots.fig_group_bars(gtabs, out / "fig_shap_groups.png", f"묶음별 중요도 — {a.strategy}")
    plots.fig_index_season_heatmap(overall, table, out / "fig_shap_index_time.png", data.INDICES,
                                   "지수 × 15일 구간 중요도 (대표값 feature)")
    plots.fig_beeswarm(shap, X, classes, list(overall.index), out / "fig_shap_beeswarm.png")
    # 작물별 상위 변수 (그 작물 쪽 기여가 큰 변수)
    top_by_crop = {c: per_class[c].sort_values(ascending=False).head(10).index.tolist() for c in classes}
    (out / "shap_top10_by_crop.json").write_text(json.dumps(top_by_crop, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- 2b) 벼·콩 지역 단위 TreeSHAP -------------------------------------------------
    if not a.skip_region:
        t0 = time.time()
        sel = y.isin(["벼", "콩"])
        Xr, yr, rr = X[sel], y[sel], region[sel]
        shp_r, cls_r, fid_r = treeshap.oof_shap(Xr, yr, rr, mode="region", n_estimators=a.n_estimators, n_jobs=a.n_jobs)
        ov_r, pc_r = treeshap.importance_tables(shp_r, cls_r, list(Xr.columns))
        save(pc_r.assign(overall=ov_r.loc[pc_r.index]), out / "shap_region_rice_soy.csv")
        from scipy.stats import spearmanr
        rho = spearmanr(overall.loc[ov_r.index], ov_r).statistic
        print(f"[2b] 벼·콩 지역 단위 TreeSHAP 완료 {time.time() - t0:.0f}s | random 분할 순위와 Spearman {rho:.3f}", flush=True)
        print("    상위 10:", ", ".join(ov_r.index[:10]), flush=True)
        plots.fig_top_features(pc_r, out / "fig_shap_region_rice_soy.png", 20, "벼·콩 지역 단위 검증 TreeSHAP 상위 20")

    # ---- 3) Boruta -------------------------------------------------------------------
    boruta_res = None
    if not a.skip_boruta:
        t0 = time.time()
        boruta_res = boruta_xgb.run_boruta(X, y, n_iter=a.boruta_iter, importance=a.boruta_importance,
                                           perc=a.boruta_perc, n_jobs=a.n_jobs)
        boruta_res = boruta_res.join(overall.rename("mean_abs_shap")).join(stab[["top_k_freq"]])
        save(boruta_res.sort_values("mean_importance", ascending=False), out / "boruta_result.csv")
        cnt = boruta_res.decision.value_counts().to_dict()
        print(f"[3] Boruta 완료 {time.time() - t0:.0f}s | {cnt}", flush=True)
        plots.fig_boruta(boruta_res, out / "fig_boruta.png")
        # Boruta 와 SHAP 의 일치도: 채택 변수 중 SHAP 상위에 든 비율
        k = int((boruta_res.decision == "confirmed").sum())
        if k > 0:
            top_shap = set(overall.index[:k])
            conf = set(boruta_res.index[boruta_res.decision == "confirmed"])
            print(f"    채택 {k}개 중 SHAP 상위 {k}개와 겹침 {len(top_shap & conf)}개 ({len(top_shap & conf) / k:.0%})", flush=True)

    # ---- 4) 제거 실험 + 부분집합 ------------------------------------------------------
    if not a.skip_ablation:
        t0 = time.time()
        dims = ["index", "season"] + (["stat"] if a.dist else [])
        abl = ablation.run_ablation(X, y, table, dims, seeds=tuple(range(a.ablation_seeds)),
                                    n_estimators=a.n_estimators, n_jobs=a.n_jobs)
        save(abl.set_index("group"), out / "ablation.csv")
        plots.fig_ablation(abl, out / "fig_ablation.png")
        print(f"[4] 제거 실험 완료 {time.time() - t0:.0f}s", flush=True)
        subsets = {"전체": list(X.columns)}
        top_k = [20, 50, 100]
        for k in top_k:
            if k < X.shape[1]:
                subsets[f"SHAP 상위 {k}"] = list(overall.index[:k])
        if boruta_res is not None:
            subsets["Boruta 채택"] = boruta_res.index[boruta_res.decision == "confirmed"].tolist()
            subsets["Boruta 채택+미확정"] = boruta_res.index[boruta_res.decision != "rejected"].tolist()
        sub = ablation.run_subset(X, y, subsets, seeds=tuple(range(a.ablation_seeds)), n_estimators=a.n_estimators, n_jobs=a.n_jobs)
        save(sub.set_index("subset"), out / "subset_performance.csv")

    print(f"완료 {time.time() - t00:.0f}s -> {out}", flush=True)


if __name__ == "__main__":
    main()
