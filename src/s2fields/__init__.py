"""s2fields: Sentinel-2 필지 통계 수집(STAC / Earth Engine)과 작물 분류.

  s2fields.stac            Planetary Computer STAC 로 L2A 다운로드 + 필지 통계   (s2-stac)
  s2fields.gee             Google Earth Engine 으로 L2A 다운로드 + 필지 통계     (s2-gee)
  s2fields.classification  필지 feature 생성(features) + Random Forest(rf_classify)  (s2-rf)

무거운 의존성(rasterio, ee, sklearn)은 각 서브모듈을 import 할 때만 필요하다.
"""
__version__ = "0.1.0"
