"""기존 Sentinel-2 추출 함수(s2fields.stac)를 수정 없이 불러온다.
planetary_computer / pystac_client 는 검색용이라 stub 처리 (추출 함수에는 불필요)."""
import sys
import types

import config as C

for m in ("planetary_computer", "pystac_client"):
    if m not in sys.modules:
        mod = types.ModuleType(m)
        mod.Client = object
        mod.sign_inplace = None
        sys.modules[m] = mod
sys.path.insert(0, str(C.S2FIELDS_PARENT))
from s2fields.stac import field_coverage, field_labels, weighted_mean  # noqa: E402,F401
