@echo off
setlocal
chcp 65001 >nul
set "LAB=%~dp0"
cd /d "%LAB%"
title D1 status - revision r2 (read-only)
powershell -NoProfile -Command "$dir = Join-Path $env:LAB 'reports\d1_deepline_20260928_r2'; foreach ($p in @('d1_pool1','d1_pool2')) { $f = Join-Path $dir (Join-Path $p 'DECISION_LOG.json'); if (Test-Path $f) { Write-Host ('=== ' + $p + ' ==='); (Get-Content $f -Raw | ConvertFrom-Json) | Select-Object -Last 6 | ForEach-Object { $_ | ConvertTo-Json -Compress } } else { Write-Host ($p + ': not launched') } }"
pause
