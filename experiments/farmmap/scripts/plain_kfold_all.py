"""안성 전체(서운+변경추가) 일반 5-fold, 2x2 (영상 x 라벨), 그룹별(서운/변경추가) 정확도."""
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
FM = PATHS.FARMMAP_OUT; R = FM / "results_anseong_all"
g = pd.read_csv(PATHS.FARMMAP_WORK_ALL / "farmmap_fields_meta.csv", dtype={"field_id": str}, encoding="utf-8-sig")[["field_id", "group"]]
w = pd.read_csv(R / "per_field_wide.csv", dtype={"field_id": str}, encoding="utf-8-sig").merge(g, on="field_id").sort_values("field_id").reset_index(drop=True)
strata = (w.label_2025 + w.label_2026).to_numpy()
X = {y: pd.read_csv(R / f"feature_matrix_anseong_all_{y}.csv", dtype={"field_id": str}, encoding="utf-8-sig").set_index("field_id").loc[w.field_id].to_numpy(float) for y in (2025, 2026)}
rows = []
for seed in (0, 1, 2):
    fold = assign_folds(strata, seed)
    for iy in (2025, 2026):
        for ly in (2025, 2026):
            y = w[f"label_{ly}"].to_numpy(); pred = np.empty(len(y), dtype=object)
            for f in range(5):
                te = fold == f
                clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", n_jobs=-1, random_state=seed).fit(X[iy][~te], y[~te])
                pred[te] = clf.predict(X[iy][te])
            ok = pred == y
            for nm, msk in (("전체", np.ones(len(y), bool)), ("서운", (w.group == "서운").to_numpy()), ("변경추가84", (w.group == "변경추가").to_numpy()),
                            ("서운 변경11", ((w.group == "서운") & (w.label_changed == 1)).to_numpy()), ("변경 95개", (w.label_changed == 1).to_numpy())):
                rows.append({"seed": seed, "img": iy, "label": ly, "group": nm, "n": int(msk.sum()), "acc": ok[msk].mean()})
D = pd.DataFrame(rows); D.to_csv(FM / "results_plain_kfold5_anseong_all.csv", index=False, encoding="utf-8-sig")
M = D.groupby(["group", "img", "label"]).agg(n=("n", "first"), acc=("acc", "mean")); M["acc"] = (M.acc * 100).round(2)
print(M.to_string())
for gp in ("전체", "서운", "변경추가84", "변경 95개"):
    a = lambda i, l: M.loc[(gp, i, l), "acc"]
    print(f"{gp}: 총 {a(2026,2026)-a(2025,2025):+.2f} | 영상효과 {a(2026,2025)-a(2025,2025):+.2f} | 라벨효과 {a(2026,2026)-a(2026,2025):+.2f}")
s = pd.read_csv(R / "summary.csv"); print(s.groupby("year").accuracy.mean().mul(100).round(2).to_dict())
