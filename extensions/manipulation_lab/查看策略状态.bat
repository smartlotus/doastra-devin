@echo off
chcp 65001 >nul
title Strategy Status
for %%A in (s0_uniform_noscreen s1_uniform_p038 s2_phasev2_p038) do (
  echo === %%A ===
  powershell -NoProfile -Command "if (Test-Path 'reports\strategy_comparison_20260927\%%A\COST_LEDGER.json') { $l = Get-Content 'reports\strategy_comparison_20260927\%%A\COST_LEDGER.json' | ConvertFrom-Json; $l.candidates | ForEach-Object { '{0} {1} screen={2} status={3} dx_gate={4} active={5}' -f $_.seed, $_.run, $_.screen, $_.status, $_.dx_gate, [math]::Round($_.active_seconds) } } else { Write-Host 'not launched yet' }"
)
pause
