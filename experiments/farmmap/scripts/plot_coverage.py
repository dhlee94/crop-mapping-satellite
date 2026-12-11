"""안성 서운 2025 vs 2026: 5~10월 Sentinel-2 관측이 비어있는(구름/그림자 등으로 가려진) 정도.

유효 관측 = 필지 내 유효 면적 비율(valid_frac) >= 0.5 (학습에 쓴 기준과 동일). 같은 날 두 타일이 겹치면 하나라도 유효하면 유효.
출력: OUT/coverage_anseong.png, OUT/coverage_anseong_by_date.csv
"""
import sys as _sys
from pathlib import Path as _Path
_sys.path.append(str(next(p for p in _Path(__file__).resolve().parents if (p / "configs" / "paths.py").exists())))
from configs import paths as PATHS  # noqa: E402
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import rcParams

sys.path.insert(0, str(Path(__file__).parent))
from reverse_kfold import MIN_VALID, load_stats  # noqa: E402

rcParams["font.family"] = "Noto Sans KR"
rcParams["axes.unicode_minus"] = False
SURF, INK, SEC, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e1e0d9"
Y = {2025: "#86b6ef", 2026: "#1c5cab"}
MONTHS = [5, 6, 7, 8, 9, 10]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default=str(PATHS.FARMMAP_WORK))
    ap.add_argument("--out", default=str(PATHS.FARMMAP_OUT / "results_matched"))
    ap.add_argument("--region", default="anseong_seoun")
    a = ap.parse_args()
    meta = pd.read_csv(Path(a.work) / "farmmap_fields_meta.csv", dtype={"field_id": str}, encoding="utf-8-sig")
    fields = meta[meta.region == "안성 서운"]["field_id"].tolist()
    N = len(fields)

    by_date, by_month, nobs = {}, {}, {}
    for year in (2025, 2026):
        d = load_stats(a.work, a.region, year)
        d = d[(d["valid_frac"] >= MIN_VALID) & d["field_id"].isin(fields)]
        d = d.drop_duplicates(["field_id", "date"])                      # 같은 날 타일 중복 제거
        by_date[year] = d.groupby("date")["field_id"].nunique() / N * 100
        d["m"] = d["date"].dt.month
        per_fm = d.groupby(["field_id", "m"]).size().unstack(fill_value=0).reindex(fields, fill_value=0)
        per_fm = per_fm.reindex(columns=MONTHS, fill_value=0)
        by_month[year] = (per_fm == 0).mean() * 100
        nobs[year] = per_fm.sum(axis=1)

    fig, axs = plt.subplots(1, 3, figsize=(16, 4.8), facecolor=SURF, gridspec_kw=dict(width_ratios=[1.6, 1, 1]))
    for ax in axs:
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=.7)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SEC)

    # A: 촬영일별 유효 필지 비율 (x = 5/1 기준 경과일)
    ax = axs[0]
    for year, off in ((2025, -.8), (2026, .8)):
        s = by_date[year]
        x = (s.index - pd.Timestamp(f"{year}-05-01")).days + off
        ax.bar(x, s.values, width=1.5, color=Y[year], label=f"{year} (촬영 {len(s)}일)")
    ticks = [(pd.Timestamp(f"2025-{m:02d}-01") - pd.Timestamp("2025-05-01")).days for m in MONTHS]
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{m}월" for m in MONTHS])
    ax.set_ylim(0, 125)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("유효 관측 필지 비율 (%)", color=SEC)
    ax.set_title("촬영일별: 그 날 구름 없이 관측된 필지 비율", color=INK, fontsize=12, loc="left", fontweight="bold")
    ax.legend(frameon=False, labelcolor=SEC, loc="upper left", ncol=2)

    # B: 월별로 유효 관측이 한 번도 없는 필지 비율
    ax = axs[1]
    w = .38
    for j, year in enumerate((2025, 2026)):
        v = by_month[year].reindex(MONTHS).to_numpy()
        bars = ax.bar(np.arange(len(MONTHS)) + (j - .5) * w, v, width=w, color=Y[year], label=str(year))
        for b_, val in zip(bars, v):
            ax.text(b_.get_x() + b_.get_width() / 2, val + 1.5, f"{val:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(range(len(MONTHS)))
    ax.set_xticklabels([f"{m}월" for m in MONTHS])
    ax.set_ylim(0, 108)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("그 달 유효 관측 0회인 필지 (%)", color=SEC)
    ax.set_title("월별로 완전히 빈 필지", color=INK, fontsize=12, loc="left", fontweight="bold")
    ax.legend(frameon=False, labelcolor=SEC, loc="upper left")

    # C: 필지당 유효 관측 수 분포
    ax = axs[2]
    bins = np.arange(0, 41, 2)
    for year in (2025, 2026):
        ax.hist(nobs[year], bins=bins, histtype="stepfilled", color=Y[year], alpha=.55 if year == 2025 else .45,
                edgecolor=Y[year], lw=1.6, label=f"{year} 중앙값 {nobs[year].median():.0f}회")
    ax.set_xlabel("필지당 5~10월 유효 관측 수", color=SEC)
    ax.set_ylabel("필지 수", color=SEC)
    ax.set_title("필지당 유효 관측 수", color=INK, fontsize=12, loc="left", fontweight="bold")
    ax.legend(frameon=False, labelcolor=SEC, loc="upper right")

    fig.suptitle(f"안성 서운 {N:,}필지, 5~10월 Sentinel-2 유효 관측 (valid_frac ≥ {MIN_VALID})",
                 color=INK, fontsize=13, x=.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, .94))
    out = Path(a.out)
    fig.savefig(out / "coverage_anseong.png", dpi=150, facecolor=SURF)
    pd.concat({y: by_date[y].rename("valid_field_pct") for y in by_date}, names=["year", "date"]).reset_index() \
        .to_csv(out / "coverage_anseong_by_date.csv", index=False, encoding="utf-8-sig")

    print("월별 촬영일 수 / 필지당 평균 유효 관측 수:")
    for y in (2025, 2026):
        d = load_stats(a.work, a.region, y)
        d = d[(d["valid_frac"] >= MIN_VALID) & d["field_id"].isin(fields)].drop_duplicates(["field_id", "date"])
        d["m"] = d["date"].dt.month
        print(y, {m: (int(d[d.m == m]["date"].nunique()), round(len(d[d.m == m]) / N, 1)) for m in MONTHS})
    print("월별 유효 관측 0회 필지 (%):")
    print(pd.DataFrame(by_month).round(1).T.to_string())
    for y in (2025, 2026):
        s = by_date[y]
        print(f"{y}: 촬영일 {len(s)}일, 날짜별 유효 필지 평균 {s.mean():.1f}%, 중앙값 {s.median():.1f}%, "
              f">=80% 인 날 {(s >= 80).sum()}일, <20% 인 날 {(s < 20).sum()}일 | 필지당 유효 관측 평균 {nobs[y].mean():.1f}, "
              f"0회 필지 {(nobs[y] == 0).sum()}개")


if __name__ == "__main__":
    main()
