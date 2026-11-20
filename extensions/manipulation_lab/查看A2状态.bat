@echo off
chcp 65001 >nul
title A2 Status
powershell -NoProfile -Command "if (Test-Path 'reports\a2_placement_20260927\DECISION_LOG.json') { $e = Get-Content 'reports\a2_placement_20260927\DECISION_LOG.json' | ConvertFrom-Json; Write-Host ('entries: ' + $e.Count); $e | Select-Object -Last 8 | ForEach-Object { $_ | ConvertTo-Json -Compress } } else { Write-Host 'no decision log yet' }"
pause
