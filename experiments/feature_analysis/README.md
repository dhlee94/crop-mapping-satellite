# feature_analysis — B4 피처 중요도

`iqm_full` 전략의 260피처(10개 지수 × 15일 구간 26개)에서 어떤 피처가 중요한지 확인한 실험입니다.

| 파일 | 설명 |
|---|---|
| `run_all.py` | Boruta, TreeSHAP, 묶음 중요도, 제거 실험을 한 번에 실행 |
| `boruta_xgb.py` | XGBoost 기반 Boruta(그림자 변수 방식) 직접 구현 |
| `treeshap.py` | 검증(held-out) 필지에서만 계산하는 TreeSHAP |
| `ablation.py` | 지수·계절·통계 묶음을 빼고 재학습해 macro-F1 하락 확인 |
| `groups.py` | 피처 이름을 (통계, 지수, 구간, 계절)로 풀어 묶음 계산에 사용 |
| `data.py` | 피처 행렬 로딩 (`sentinel2/scripts`의 XGBoost 비교와 같은 정의) |
| `plots.py` | 그림 |

## 실행
```bash
python experiments/feature_analysis/run_all.py --quick                    # 동작 확인용(반복·트리 수 축소)
python experiments/feature_analysis/run_all.py --strategy iqm_full        # 기본 실행
```
주요 옵션: `--strategy`, `--dist`(std·q25·q75 포함), `--boruta-iter`, `--ablation-seeds`, `--skip-boruta`, `--skip-ablation`, `--skip-region`.

- **결과 위치**: `outputs/feature_analysis/<strategy>_base/` (CSV와 그림, 리포트는 없음)
- **결과 요약**: SHAP 상위 100개가 macro-F1 0.9739로 전체 260개(0.9726)와 같았습니다. 계절 묶음 제거가 가장 크게 떨어졌고(여름 −0.0070, 가을 −0.0057), 지수 하나를 빼도 ±0.0015 안쪽이었습니다. fold 간 순위 상관은 0.866이고, 무작위 분할과 지역 분할 사이는 0.446입니다.
