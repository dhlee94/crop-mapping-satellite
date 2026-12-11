"""일반 5-fold (80% 학습 / 20% 검증), 필지 단위 층화 fold. 특징 = results_matched_v2 의 v2 특징 행렬(관측 수 맞춤, seed0), RF 300그루, 시드 3회.
reverse 와 같은 fold 배정(assign_folds). 2x2: 영상연도 x 라벨연도 -> 영상 효과 / 라벨 효과."""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import sys
from pathlib import Path
import numpy as np, pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
sys.path.insert(0, str(Path(__file__).parent))
from reverse_kfold import assign_folds

R = Path(str(PATHS.FARMMAP_OUT / "results_matched_v2"))
REG = {"anseong_seoun": "안성 서운", "haenam_sani": "해남 산이"}
W = pd.read_csv(R / "per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig")
rows = []
for reg, kr in REG.items():
    w = W[W.region == kr].sort_values("field_id").reset_index(drop=True)
    strata = (w.label_2025 + w.label_2026).to_numpy()
    X = {y: pd.read_csv(R / f"feature_matrix_{reg}_{y}.csv", dtype={"field_id": str}, encoding="utf-8-sig")
         .set_index("field_id").loc[w.field_id].to_numpy(float) for y in (2025, 2026)}
    for seed in (0, 1, 2):
        fold = assign_folds(strata, seed)
        for iy in (2025, 2026):
            for ly in (2025, 2026):
                y = w[f"label_{ly}"].to_numpy(); pred = np.empty(len(y), dtype=object)
                for f in range(5):
                    te = fold == f
                    clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed)
                    clf.fit(X[iy][~te], y[~te]); pred[te] = clf.predict(X[iy][te])
                rows.append({"region": kr, "seed": seed, "img": iy, "label": ly, "acc": (pred == y).mean(),
                             "f1": f1_score(y, pred, average="macro")})
    print(kr, "done", flush=True)
D = pd.DataFrame(rows)
D.to_csv(R.parent / "results_plain_kfold5.csv", index=False, encoding="utf-8-sig")
M = D.groupby(["region", "img", "label"])[["acc", "f1"]].mean().mul(100).round(2)
print(M.to_string())
for kr in REG.values():
    a = lambda i, l: M.loc[(kr, i, l), "acc"]
    print(f"{kr}: 2025→2026 총변화 {a(2026,2026)-a(2025,2025):+.2f}%p | 영상효과(라벨2025) {a(2026,2025)-a(2025,2025):+.2f} | 라벨효과(영상2026) {a(2026,2026)-a(2026,2025):+.2f}")
