# 전체 필지(RoI)에 대해 Google Earth Engine으로 Sentinel-2 전 밴드의 필지별 통계를
# 해상도별(10m/20m/60m) CSV로 저장한다. (s2fields.gee 사용)
# 이미지는 저장하지 않고, geojson에 있는 필지(field_id, region, crop, year_season)만 CSV에 담는다.
#
# 사용법:
#   .\run_all.ps1 -Project my-project-id      (또는 환경변수 EE_PROJECT 설정)
#   .\run_all.ps1 -Start 2026-06-01 -End 2026-08-31 -MaxCloud 100 -Limit 500
#   (기본값은 기간 내 전체 장면. 구름 낀 필지는 SCL 마스킹 + valid_frac으로 걸러낸다)
#   .\run_all.ps1 -Force        # 이미 만든 지역도 다시 처리

param(
    [string]$Project    = $env:EE_PROJECT,
    [string]$GeoJsonDir = "",   # 비우면 <루트>\data\raw\필지 지역_작물 (환경변수 FUSION_CROP_DIR 우선)
    [string]$Start      = "2025-10-01",
    [string]$End        = "2026-10-31",
    [double]$MaxCloud   = 100,
    [int]$Limit         = 500,
    [string]$OutDir     = "",   # 비우면 <루트>\data\interim\sentinel2\data_stats
    [string]$Python     = "python",
    [switch]$Force
)

$ErrorActionPreference = "Stop"
# 프로젝트 루트: configs\paths.py 가 보일 때까지 상위로 올라간다 (폴더 깊이에 의존하지 않음)
$Root = $PSScriptRoot
while ($Root -and -not (Test-Path (Join-Path $Root "configs\paths.py"))) { $Root = Split-Path $Root -Parent }
if (-not $Root) { throw "프로젝트 루트(configs\paths.py)를 찾지 못했습니다" }
if (-not $GeoJsonDir) { $GeoJsonDir = if ($env:FUSION_CROP_DIR) { $env:FUSION_CROP_DIR } else { Join-Path $Root "data\raw\필지 지역_작물" } }
if (-not $OutDir) { $OutDir = Join-Path $Root "data\interim\sentinel2\data_stats" }
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

# 밴드: 12개 전부 (L2A에는 B10 없음). 해상도별로 CSV가 나뉜다.
#  10m: B02 B03 B04 B08 + ndvi | 20m: B05 B06 B07 B8A B11 B12 | 60m: B01 B09
# 값은 필지-픽셀 겹침 면적 가중 평균, SCL 구름/그림자/눈 제외 후 재정규화, valid_frac 포함.
if (-not $Project) { throw "Earth Engine 프로젝트 ID가 필요합니다: -Project <id> 또는 환경변수 EE_PROJECT" }

$GeoJsonDir = (Resolve-Path $GeoJsonDir).Path
$Script = @("-m", "s2fields.gee")
$Files = Get-ChildItem $GeoJsonDir -Filter *.geojson | Sort-Object Name
if (-not $Files) { throw "geojson 파일이 없습니다: $GeoJsonDir" }

Write-Host "지역 $($Files.Count)개 | 기간 $Start ~ $End | 구름 <$MaxCloud% | 지역당 장면 $Limit"
Write-Host "프로젝트: $Project"
Write-Host "출력: $OutDir"

$failed = @()
$i = 0
foreach ($f in $Files) {
    $i++
    $name = $f.BaseName
    $csv = Join-Path $OutDir "$name\${name}_stats_10m.csv"
    if ((Test-Path $csv) -and -not $Force) {
        Write-Host "[$i/$($Files.Count)] $name - 이미 있음, 건너뜀"
        continue
    }
    & $Python @Script --project $Project --geojson $f.FullName --start $Start --end $End `
        --max-cloud $MaxCloud --limit $Limit --stats-only --out $OutDir
    if ($LASTEXITCODE -ne 0) {
        Write-Warning "$name 실패 (exit $LASTEXITCODE)"
        $failed += $name
    }
}

# 지역별 CSV를 해상도별로 하나씩 합치기: all_stats_10m.csv / _20m / _60m
foreach ($res in @("10m","20m","60m")) {
    $rows = Get-ChildItem $OutDir -Recurse -Filter "*_stats_$res.csv" |
            Where-Object { $_.Name -notlike "all_*" } |
            ForEach-Object { Import-Csv $_.FullName -Encoding UTF8 }
    if ($rows) {
        $all = Join-Path $OutDir "all_stats_$res.csv"
        # 정렬: 지역 -> 작물 -> 필지ID(숫자 자연 정렬) -> 날짜 -> 장면ID
        $nat = { [regex]::Replace([string]$_.field_id, '\d+', { param($m) $m.Value.PadLeft(10, '0') }) }
        $rows = $rows | Sort-Object region, crop, $nat, date, scene_id
        $rows | Export-Csv $all -NoTypeInformation -Encoding UTF8
        Write-Host "합본 저장: $all ($(@($rows).Count)행)"
    }
}
if ($failed) { Write-Warning "실패한 지역: $($failed -join ', ')  (다시 실행하면 실패한 지역만 재시도)" }
