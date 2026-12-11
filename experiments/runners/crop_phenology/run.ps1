# 사용법: .\run.ps1 [작물폴더명] [main.py run 추가 옵션...]
#   .\run.ps1                      # 콩, 전체 지역·필지
#   .\run.ps1 콩 --region 충북_충주시 --n 6
#   .\run.ps1 콩 --year 2025 --plot
Set-Location $PSScriptRoot
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONIOENCODING = "utf-8"

$crop = if ($args.Count -gt 0) { $args[0] } else { "콩" }
$rest = if ($args.Count -gt 1) { $args[1..($args.Count - 1)] } else { @() }

python main.py run --data-crop $crop @rest
