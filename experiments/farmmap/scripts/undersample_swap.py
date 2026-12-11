"""클래스 불균형(안성: 논 35% / 밭 65%)을 언더샘플링으로 맞춘 2x2 실험 (영상 연도 x 라벨 연도).

시드마다 '두 해 모두 밭'인 필지를 무작위로 덜어내 논:밭 = 1:1 로 맞춘다.
  - 2025/2026 라벨이 다른 필지(논<->밭)와 두 해 모두 논인 필지는 전부 유지
  - 선택된 필지 집합은 두 영상 연도 x 두 라벨 연도에 동일하게 사용 (비교의 공정성)
절차: 관측 수 맞춤(match_obs) + v2 특징 + 리버스 k-fold (기본 k=3) + RF (class_weight=balanced), 시드 기본 0,1,2
지표: accuracy(=균형 상태라 balanced accuracy 와 거의 같음), macro-F1, 클래스별 recall
출력(OUT): per_field_long.csv (선택된 필지만), summary.csv, per_field_wide.csv (시드 평균, 선택 횟수 포함)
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
from sklearn.metrics import f1_score, recall_score

sys.path.insert(0, str(Path(__file__).parent))
from matched_kfold import match_obs  # noqa: E402
from matched_kfold_v2 import build_features_v2  # noqa: E402
from reverse_kfold import REGIONS, assign_folds, load_stats, reverse_kfold  # noqa: E402


def pick_balanced(m, seed):
    """논 수 = 밭 수 가 되도록 '두 해 모두 밭' 필지만 덜어낸다. 선택된 위치 인덱스(정렬) 반환."""
    rng = np.random.default_rng(1000 + seed)
    both_bat = np.where((m["label_2025"] == "밭") & (m["label_2026"] == "밭"))[0]
    keep_fixed = np.where(~((m["label_2025"] == "밭") & (m["label_2026"] == "밭")))[0]
    n_nong25 = int((m["label_2025"] == "논").sum())
    n_bat_fixed25 = int((m.loc[keep_fixed, "label_2025"] == "밭").sum())
    n_take = max(0, n_nong25 - n_bat_fixed25)          # 2025 라벨 기준 논=밭 이 되도록 (2026 은 거의 동일)
    take = rng.choice(both_bat, size=min(n_take, len(both_bat)), replace=False)
    return np.sort(np.concatenate([keep_fixed, take]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(PATHS.FARMMAP_WORK))
    ap.add_argument("--out", default=str(PATHS.FARMMAP_OUT / "results_undersample_anseong_k3"))
    ap.add_argument("--region", default="anseong_seoun")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--k", type=int, default=3)
    a = ap.parse_args()
    V = a.k - 1
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(Path(a.work) / "farmmap_fields_meta.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    reg, reg_kr = a.region, REGIONS[a.region]
    m = meta[meta["region"] == reg_kr].sort_values("field_id").reset_index(drop=True)
    fields = m["field_id"].tolist()
    raw = {y: load_stats(a.work, reg, y) for y in (2025, 2026)}

    long_rows, summ = [], []
    for seed in a.seeds:
        sel = pick_balanced(m, seed)
        ms = m.iloc[sel].reset_index(drop=True)
        d25, d26 = match_obs(raw[2025], raw[2026], seed)
        feats = {}
        for iy, d in ((2025, d25), (2026, d26)):
            feats[iy] = build_features_v2(d, fields).drop(columns=["n_obs"]).to_numpy(dtype=float)[sel]
        strata = (ms["label_2025"] + ms["label_2026"]).to_numpy()
        fold = assign_folds(strata, seed, k=a.k)
        print(f"seed{seed}: 선택 {len(ms)}필지 | 2025 라벨 논 {(ms.label_2025 == '논').sum()} 밭 {(ms.label_2025 == '밭').sum()}"
              f" | 2026 라벨 논 {(ms.label_2026 == '논').sum()} 밭 {(ms.label_2026 == '밭').sum()}", flush=True)
        for iy in (2025, 2026):
            for ly in (2025, 2026):
                y = ms[f"label_{ly}"].to_numpy()
                P = reverse_kfold(feats[iy], y, fold, seed, k=a.k)
                nc = (P == y[:, None]).sum(1)
                part = pd.DataFrame({"field_id": ms["field_id"], "region": reg_kr, "imagery_year": iy, "label_year": ly,
                                     "seed": seed, "k": a.k, "n_validations": V, "label": y,
                                     "area_m2": ms[f"area_{ly}_m2"], "fold": fold, "label_changed": ms["label_changed"],
                                     "n_correct": nc, "n_wrong": V - nc})
                for j in range(V):
                    part[f"pred_{j + 1}"] = P[:, j]
                long_rows.append(part)
                yt, yp = np.repeat(y, V), P.reshape(-1)
                summ.append({"region": reg_kr, "imagery_year": iy, "label_year": ly, "seed": seed, "k": a.k,
                             "n_fields": len(ms), "accuracy": float((yt == yp).mean()),
                             "macro_f1": float(f1_score(yt, yp, average="macro")),
                             "recall_논": float(recall_score(yt, yp, labels=["논"], average=None)[0]),
                             "recall_밭": float(recall_score(yt, yp, labels=["밭"], average=None)[0]),
                             "frac_all_correct": float((nc == V).mean()), "frac_all_wrong": float((nc == 0).mean())})
                s = summ[-1]
                print(f"  영상{iy} x 라벨{ly}: acc={s['accuracy']:.4f} f1={s['macro_f1']:.4f} "
                      f"recall 논 {s['recall_논']:.3f} 밭 {s['recall_밭']:.3f}", flush=True)

    long = pd.concat(long_rows, ignore_index=True)
    long.to_csv(out / "per_field_long.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(summ).to_csv(out / "summary.csv", index=False, encoding="utf-8-sig")
    wide = m[["field_id", "region", "label_2025", "label_2026", "label_changed", "area_2025_m2", "area_2026_m2"]].copy()
    cnt = long[(long.imagery_year == 2025) & (long.label_year == 2025)].groupby("field_id")["seed"].nunique()
    wide["n_seeds_selected"] = wide["field_id"].map(cnt).fillna(0).astype(int)
    for iy in (2025, 2026):
        for ly in (2025, 2026):
            l = long[(long.imagery_year == iy) & (long.label_year == ly)]
            pv = l.groupby("field_id")["n_correct"].mean() / V
            wide[f"acc_img{iy}_lab{ly}"] = wide["field_id"].map(pv)
    wide.to_csv(out / "per_field_wide.csv", index=False, encoding="utf-8-sig")
    print("저장:", out)


if __name__ == "__main__":
    main()
