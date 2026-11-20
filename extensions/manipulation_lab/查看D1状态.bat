@echo off
chcp 65001 >nul
title D1 Status
for %%P in (d1_pool1 d1_pool2) do (
  echo === %%P ===
  powershell -NoProfile -Command "if (Test-Path 'reports\d1_deepline_20260928\%%P\DECISION_LOG.json') { $e = Get-Content 'reports\d1_deepline_20260928\%%P\DECISION_LOG.json' | ConvertFrom-Json; $e | Select-Object -Last 6 | ForEach-Object { $_ | ConvertTo-Json -Compress } } else { Write-Host 'not launched' }"
)
pause
