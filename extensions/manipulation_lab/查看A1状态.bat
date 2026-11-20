@echo off
chcp 65001 >nul
title A1 Status
powershell -NoProfile -Command "if (Test-Path 'reports\a1_placement_20260927\DECISION_LOG.json') { $e = Get-Content 'reports\a1_placement_20260927\DECISION_LOG.json' | ConvertFrom-Json; Write-Host ('entries: ' + $e.Count); $e | Select-Object -Last 8 | ForEach-Object { $_ | ConvertTo-Json -Compress } } else { Write-Host 'no decision log yet' }"
pause
