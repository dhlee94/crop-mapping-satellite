"""해남(results_matched_v2) + 안성 전체(results_anseong_all) 필지별 CSV.
  라벨: 2025 / 2026 / 변경 여부·방향
  리버스 5-fold: 연도별 맞춘 횟수(시드별 0~4, 합 0~12), 최종 예측(12표 다수결), P(논), 상태(해소/신규/지속; 3번 이상 틀림 기준)
  일반 5-fold:  연도별(영상·라벨 같은 해) 시드별 예측, 다수결 예측, 맞춘 시드 수(0~3)
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
sys.path.insert(0, str(Path(__file__).parent))
from reverse_kfold import assign_folds
FM = PATHS.FARMMAP_OUT
SRC = [("해남 산이", "haenam_sani", FM / "results_matched_v2", "해남 산이"), ("안성 전체", "anseong_all", FM / "results_anseong_all", "안성 전체")]
out = []
for kr, key, R, rname in SRC:
    W = pd.read_csv(R / "per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    W = W[W.region == rname].sort_values("field_id").reset_index(drop=True)
    L = pd.read_csv(R / "per_field_long.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    L = L[L.region == rname]
    g3 = pd.read_csv(R / "wrong_ge3.csv", dtype={"field_id": str}, encoding="utf-8-sig") if (R / "wrong_ge3.csv").exists() else None
    df = pd.DataFrame({"지역": kr, "field_id": W.field_id, "면적_m2(2026)": W.area_2026_m2, "라벨_2025": W.label_2025, "라벨_2026": W.label_2026,
                       "라벨변경": W.label_changed})
    df["변경방향"] = np.where(df.라벨변경 == 1, df.라벨_2025 + "→" + df.라벨_2026, "")
    plain_seed = {}
    strata = (W.label_2025 + W.label_2026).to_numpy()
    X = {y: pd.read_csv(R / f"feature_matrix_{key}_{y}.csv", dtype={"field_id": str}, encoding="utf-8-sig").set_index("field_id").loc[W.field_id].to_numpy(float) for y in (2025, 2026)}
    for y in (2025, 2026):
        l = L[L.year == y].set_index("field_id")
        votes = pd.concat([l[l.seed == s][[f"pred_{j}" for j in range(1, 5)]] for s in sorted(l.seed.unique())], axis=1).loc[W.field_id]
        for s in sorted(l.seed.unique()):
            df[f"리버스_{y}_맞춤횟수_seed{s}(0~4)"] = l[l.seed == s]["n_correct"].reindex(W.field_id).to_numpy()
        df[f"리버스_{y}_맞춤횟수_합(0~12)"] = sum(df[c] for c in df.columns if c.startswith(f"리버스_{y}_맞춤횟수_seed"))
        pn = (votes.to_numpy() == "논").mean(1)
        df[f"리버스_{y}_P논"] = pn.round(3)
        df[f"리버스_{y}_최종예측"] = np.where(pn > .5, "논", np.where(pn < .5, "밭", "동률"))
        lab = W[f"label_{y}"].to_numpy()
        df[f"리버스_{y}_예측=라벨"] = (df[f"리버스_{y}_최종예측"].to_numpy() == lab).astype(int)
        # 일반 5-fold (같은 해 영상, 같은 해 라벨)
        preds = []
        for seed in (0, 1, 2):
            fold = assign_folds(strata, seed); pr = np.empty(len(lab), dtype=object)
            for f in range(5):
                te = fold == f
                clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed).fit(X[y][~te], lab[~te])
                pr[te] = clf.predict(X[y][te])
            df[f"일반5fold_{y}_예측_seed{seed}"] = pr; preds.append(pr)
        P = np.array(preds); nn = (P == "논").sum(0)
        df[f"일반5fold_{y}_최종예측"] = np.where(nn >= 2, "논", "밭")
        df[f"일반5fold_{y}_맞춘시드수(0~3)"] = (P == lab[None, :]).sum(0)
    if g3 is not None:
        st = g3.set_index("field_id")["status"]; df["상태(3번이상틀림)"] = df.field_id.map(st).fillna("")
    out.append(df)
    print(kr, len(df), "변경", int(df.라벨변경.sum()))
A = pd.concat(out, ignore_index=True)
A.to_csv(FM / "필지별_결과_해남_안성.csv", index=False, encoding="utf-8-sig")
c = A[A.라벨변경 == 1]
for kr, d in c.groupby("지역"):
    print(kr, {y: (d[f"리버스_{y}_예측=라벨"].mean().round(3), (d[f"일반5fold_{y}_최종예측"] == d[f"라벨_{y}"]).mean().round(3)) for y in (2025, 2026)})
print(list(A.columns))
