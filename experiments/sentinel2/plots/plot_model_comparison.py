"""발표 7번 슬라이드용: 모델 7개 x {5클래스, 벼/비벼} x {필지 5-fold, 지역 단위}. model_comparison.csv 사용."""
import pandas as pd
import matplotlib.pyplot as plt
from s2fields.classification import features as base, plotting
plotting.setup()

d = pd.read_csv(base.OUT / "model_comparison.csv")
order = ["RandomForest", "ExtraTrees", "XGBoost", "LightGBM", "SVM(RBF)", "LogReg", "KNN"]
cols = {"RandomForest": "#8d99ae", "ExtraTrees": "#8d99ae", "XGBoost": "#e07a5f", "LightGBM": "#e07a5f",
        "SVM(RBF)": "#81b29a", "LogReg": "#81b29a", "KNN": "#81b29a"}
panels = [("5class", "field", "5클래스 / 필지 5-fold"), ("5class", "region", "5클래스 / 지역 단위"),
          ("binary", "field", "벼 vs 비벼 / 필지 5-fold"), ("binary", "region", "벼 vs 비벼 / 지역 단위")]
fig, axes = plt.subplots(2, 2, figsize=(15, 8.5), sharey=True)
for ax, (t, c, title) in zip(axes.ravel(), panels):
    s = d[(d.task == t) & (d.cv == c)].set_index("model").loc[order]
    best = s.macro_f1.idxmax()
    ax.barh(order[::-1], s.macro_f1[::-1], color=[cols[m] for m in order[::-1]])
    for i, m in enumerate(order[::-1]):
        ax.text(s.macro_f1[m] + .01, i, f"{s.macro_f1[m]:.3f}" + ("  ★" if m == best else ""),
                va="center", fontweight="bold" if m == best else None, fontsize=11)
    ax.set_xlim(0, 1.12)
    ax.set_title(f"{title}   (최고-최저 차이 {s.macro_f1.max() - s.macro_f1.min():.3f})", loc="left")
    plotting.clean_axes(ax)
for ax in axes[1]:
    ax.set_xlabel("Macro F1")
from matplotlib.patches import Patch
fig.legend(handles=[Patch(fc="#8d99ae", label="배깅 트리 (RF, ExtraTrees)"), Patch(fc="#e07a5f", label="부스팅 (XGBoost, LightGBM)"),
                    Patch(fc="#81b29a", label="그 외 (SVM, LogReg, KNN)")], loc="lower center", ncol=3, frameon=False)
fig.tight_layout(rect=(0, .05, 1, 1)); plotting.save(fig, "slide7_model_comparison.png")
print(d.pivot_table(index="model", columns=["task", "cv"], values="macro_f1").loc[order].round(3))
