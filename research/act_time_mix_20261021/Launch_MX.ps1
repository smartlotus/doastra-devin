$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path (Join-Path $PSScriptRoot '../..')).Path
$taskOwner = Join-Path $taskRoot 'reports/act_time_mix_20261021/local/execution/OWNER.json'
if (Test-Path -LiteralPath $taskOwner) { throw 'Existing MX owner record: inspect its exact identity and result; do not allocate again.' }
if (-not (Test-Path -LiteralPath (Join-Path $taskRoot 'plans/act_time_mix_20261021/PUBLIC_TICKET.json'))) { throw 'Exact public MX ticket is missing. No allocation requested.' }
$taskPython = (Get-Command python).Source
Start-Process -FilePath $taskPython -ArgumentList @('-B','-m','research.act_time_mix_20261021.controller') -WorkingDirectory $taskRoot -WindowStyle Hidden
Write-Host 'MX controller dispatched. Check reports/act_time_mix_20261021/DISPATCH.json and STATE.json for actual deployment.'
