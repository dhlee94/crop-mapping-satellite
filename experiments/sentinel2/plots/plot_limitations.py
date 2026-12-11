"""발표 9번 슬라이드용: 실제 관측 비율(보간 의존도)을 작물 x 구간 히트맵으로. 실행: python plot_limitations.py"""
import pandas as pd
import matplotlib.pyplot as plt
from s2fields.classification import features as base, plotting
plotting.setup()

df = base.load_all()
X, meta = base.build_features(df)
edges = plotting.bin_edges()
lab = [f"{e.month}/{e.day}" for e in edges[:-1]]
df["bin"] = pd.cut(df.date, edges, labels=False)
obs = (df.dropna(subset=["bin"]).assign(bin=lambda d: d.bin.astype(int))
         .groupby(["field_id", "bin"]).size().unstack(fill_value=0).reindex(columns=range(len(lab)), fill_value=0) > 0)
obs = obs.reindex(meta.field_id)                      # 모델에 쓰인 필지만
crop = meta.set_index("field_id").crop
order = plotting.CROP_ORDER
cov = pd.DataFrame({c: obs[crop.reindex(obs.index) == c].mean() for c in order}).T
cov.columns = lab
print(cov.round(2).to_string())

interp_share = 1 - obs.values.mean()
per_crop = {c: 1 - obs[crop.reindex(obs.index) == c].values.mean() for c in order}
heavy = (1 - obs.mean(axis=1) > .5).mean()
print("\n전체 보간 비중 %.1f%%" % (interp_share * 100), {k: round(v * 100, 1) for k, v in per_crop.items()})
print("보간 구간이 절반 넘는 필지 비율 %.1f%%" % (heavy * 100))
summer = [i for i, e in enumerate(edges[:-1]) if 7 <= e.month <= 9]
print("7~9월 구간 보간 비중 %.1f%%" % ((1 - obs.iloc[:, summer].values.mean()) * 100))
tail = df[df.date > edges[-1]]
print("10/27 이후 버려진 관측: %d건 (전체 %d건의 %.1f%%)" % (len(tail), len(df), len(tail) / len(df) * 100))
print("필지 수가 5 미만인 지역:", (meta.groupby("region").size() < 5).sum(), "/", meta.region.nunique())

fig, ax = plt.subplots(figsize=(13, 3.8))
im = ax.imshow(cov.values, cmap="Blues", vmin=0, vmax=1, aspect="auto")
ax.set_xticks(range(len(lab)), lab, rotation=45); ax.set_yticks(range(len(order)), order)
for i in range(cov.shape[0]):
    for j in range(cov.shape[1]):
        v = cov.values[i, j]; ax.text(j, i, f"{v:.0%}", ha="center", va="center", fontsize=10, color="w" if v > .6 else "k")
ax.set_xlabel("구간 시작일 (15일 간격)"); ax.set_title("구간별로 실제 관측이 있는 필지 비율 (낮을수록 보간값 비중이 큼)", loc="left")
fig.colorbar(im, ax=ax, fraction=.025)
fig.tight_layout(); plotting.save(fig, "slide9_observation_coverage.png")
