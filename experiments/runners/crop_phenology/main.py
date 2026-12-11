"""진입점 (cropphen.cli 로 위임).

  python main.py run                                  # 콩, 전체 지역·전체 필지
  python main.py run --region 충북_충주시 --n 6          # 한 지역, 관측 많은 6개 필지
  python main.py run --fields-from <geojson 폴더>       # 폴더의 필지만
  python main.py plots                                # 지역별 그래프
자세한 옵션: python main.py <명령> -h
"""
from cropphen.cli import main

if __name__ == "__main__":
    main()
