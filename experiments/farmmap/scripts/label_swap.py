"""영상 고정, 라벨만 교체하는 2x2 실험.

같은 연도 영상 특징(관측 수 맞춤, v2 특징)에 2025 라벨 / 2026 라벨을 각각 붙여 리버스 5-fold 를 돌린다.
  영상 2025 x 라벨 {2025, 2026},  영상 2026 x 라벨 {2025, 2026}
fold 배정과 모델·시드는 완전히 동일 -> 정확도 차이는 라벨 차이에서만 온다.
출력(OUT 기본 results_label_swap): per_field_long.csv, per_field_wide.csv, summary.csv
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).parent))
from matched_kfold import match_obs  # noqa: E402
from matched_kfold_v2 import build_features_v2  # noqa: E402
from reverse_kfold import REGIONS, assign_folds, load_stats, reverse_kfold  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(PATHS.FARMMAP_WORK))
    ap.add_argument("--out", default=str(PATHS.FARMMAP_OUT / "results_label_swap"))
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--months", nargs="+", type=int, default=[5, 6, 7, 8, 9, 10], help="사용할 월 (예: 5 6)")
    ap.add_argument("--k", type=int, default=5, help="리버스 k-fold: 1개 fold 로 학습, 나머지 k-1개로 검증 (필지당 k-1번 검증)")
    ap.add_argument("--model", default="rf", choices=["rf", "logreg"], help="분류 모델")
    a = ap.parse_args()
    V = a.k - 1   # 필지당 검증 횟수
    import matched_kfold_v2 as v2
    import reverse_kfold as rk
    rk.MONTHS = list(a.months)   # build_features / v2 가 이 값을 참조
    v2.MONTHS = list(a.months)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(Path(a.work) / "farmmap_fields_meta.csv", dtype={"field_id": str}, encoding="utf-8-sig")

    long_rows, summ = [], []
    for reg, reg_kr in REGIONS.items():
        m = meta[meta["region"] == reg_kr].sort_values("field_id").reset_index(drop=True)
        fields = m["field_id"].tolist()
        strata = (m["label_2025"] + m["label_2026"]).to_numpy()
        raw = {y: load_stats(a.work, reg, y) for y in (2025, 2026)}
        raw = {y: d[d["date"].dt.month.isin(a.months)] for y, d in raw.items()}
        for seed in a.seeds:
            d25, d26 = match_obs(raw[2025], raw[2026], seed)
            feats = {}
            for iy, d in ((2025, d25), (2026, d26)):
                Xf = build_features_v2(d, fields)
                if seed == a.seeds[0]:
                    print(f"  [{reg_kr} {iy}] 필지당 유효 관측(중앙값) {Xf['n_obs'].median():.0f}, 0회 필지 {(Xf['n_obs'] == 0).sum()}개", flush=True)
                feats[iy] = Xf.drop(columns=["n_obs"]).to_numpy(dtype=float)
            fold = assign_folds(strata, seed, k=a.k)
            for iy in (2025, 2026):
                for ly in (2025, 2026):
                    y = m[f"label_{ly}"].to_numpy()
                    P = reverse_kfold(feats[iy], y, fold, seed, k=a.k, model=a.model)
                    nc = (P == y[:, None]).sum(1)
                    part = pd.DataFrame({"field_id": fields, "region": reg_kr, "imagery_year": iy, "label_year": ly,
                                         "seed": seed, "k": a.k, "model": a.model, "n_validations": V, "label": y,
                                         "area_m2": m[f"area_{ly}_m2"], "fold": fold,
                                         "label_changed": m["label_changed"], "n_correct": nc, "n_wrong": V - nc})
                    for j in range(V):
                        part[f"pred_{j + 1}"] = P[:, j]
                    long_rows.append(part)
                    yt, yp = np.repeat(y, V), P.reshape(-1)
                    summ.append({"region": reg_kr, "imagery_year": iy, "label_year": ly, "seed": seed, "k": a.k, "model": a.model,
                                 "accuracy": float((yt == yp).mean()),
                                 "macro_f1": float(f1_score(yt, yp, average="macro")),
                                 "frac_all_correct": float((nc == V).mean()), "frac_all_wrong": float((nc == 0).mean())})
                    print(f"{reg_kr} 영상{iy} x 라벨{ly} seed{seed}: acc={summ[-1]['accuracy']:.4f} "
                          f"f1={summ[-1]['macro_f1']:.4f}", flush=True)
    long = pd.concat(long_rows, ignore_index=True)
    long.to_csv(out / "per_field_long.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")

    wide = meta[["field_id", "region", "label_2025", "label_2026", "label_changed", "area_2025_m2", "area_2026_m2"]].copy()
    for iy in (2025, 2026):
        for ly in (2025, 2026):
            l = long[(long.imagery_year == iy) & (long.label_year == ly)]
            pv = l.groupby(["field_id", "region"])["n_correct"].mean().rename(f"n_correct_img{iy}_lab{ly}").reset_index()
            wide = wide.merge(pv, on=["field_id", "region"], how="left")
            wide[f"acc_img{iy}_lab{ly}"] = wide[f"n_correct_img{iy}_lab{ly}"] / V   # 시드 평균 정답률 (0~1)
    for iy in (2025, 2026):
        wide[f"delta_lab26_vs_lab25_img{iy}"] = wide[f"n_correct_img{iy}_lab2026"] - wide[f"n_correct_img{iy}_lab2025"]
    wide["n_validations"] = V
    wide.to_csv(out / "per_field_wide.csv", index=False, encoding="utf-8-sig")
    print("저장:", out)


if __name__ == "__main__":
    main()
