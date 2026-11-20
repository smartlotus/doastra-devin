# Scheduled automatic resume for the P2 closed-loop arm.
#
# Why this is PowerShell and not a Python helper: the project GPU admission scans the python process
# inventory for branch keywords, so a long-lived Python watcher here would be counted as an experiment
# occupier and could starve the main line before 12:20. This process owns no GPU and no run lock.
#
# It only re-enters the operation the user already authorised and already launched once. It never
# deletes a lock, never clears STOP, never changes a hash, and stops immediately on a contract or
# identity refusal instead of retrying a real defect.

param(
    [string]$Operation = 'C:\Users\28389\Desktop\doastraforgpt\extensions\manipulation_lab\.runtime\control\operations\20261011_100415_residual_d5ec61d9',
    [string]$At = '12:20',
    [string]$Deadline = '14:00',
    [int]$RetrySeconds = 60
)
$ErrorActionPreference = 'Stop'
$Lab = 'C:\Users\28389\Desktop\doastraforgpt\extensions\manipulation_lab'
$Log = Join-Path $Lab '.runtime\control\AUTO_RESUME_P2.log'
$Entry = Join-Path $Lab 'scripts\residual.ps1'
$EvalRun = Join-Path $Lab 'runs\evaluation\cubeplace_residual_20261011_B_886102_residual'
$Results = Join-Path $Operation 'results\RESULTS.json'
$Transient = @('STOP', 'lock exists', 'Exclusive experiment process conflict', 'run lock', 'insufficient', 'not idle', 'disk')

function Log([string]$Text) {
    $line = '{0}  {1}' -f (Get-Date).ToString('yyyy-MM-dd HH:mm:ss'), $Text
    Add-Content -LiteralPath $Log -Value $line -Encoding ascii
    Write-Output $line
}

New-Item -ItemType Directory -Force -Path (Split-Path -Parent $Log) | Out-Null
$tentative = [DateTime]::ParseExact((Get-Date).ToString('yyyy-MM-dd') + ' ' + $At, 'yyyy-MM-dd HH:mm', $null)
$deadlineTime = [DateTime]::ParseExact((Get-Date).ToString('yyyy-MM-dd') + ' ' + $Deadline, 'yyyy-MM-dd HH:mm', $null)
if ($deadlineTime -lt $tentative) { $deadlineTime = $deadlineTime.AddDays(1) }
Log ('watcher started pid {0}; fire at {1}; deadline {2}; operation {3}' -f $PID, $At, $Deadline, (Split-Path -Leaf $Operation))

while ((Get-Date) -lt $tentative) { Start-Sleep -Seconds 15 }
Log 'scheduled time reached'

while ((Get-Date) -lt $deadlineTime) {
    if (Test-Path -LiteralPath $Results) { Log 'results already present; nothing to do'; exit 0 }
    if ((Test-Path -LiteralPath (Join-Path $Lab '.runtime\control\active.lock')) -or
        (Test-Path -LiteralPath (Join-Path $Lab '.runtime\worker.lock'))) {
        Log 'a branch worker holds the run lock; waiting instead of double-spawning'
        Start-Sleep -Seconds $RetrySeconds
        continue
    }
    $output = & powershell -NoProfile -ExecutionPolicy Bypass -File $Entry -Action resume -Operation $Operation -Execute 2>&1 |
        Out-String
    $code = $LASTEXITCODE
    $first = (($output -split "`r?`n") | Where-Object { $_.Trim() -ne '' } | Select-Object -First 3) -join ' | '
    if ($code -eq 0) {
        Log ('resume accepted (exit 0): {0}' -f $first)
        Log 'closed-loop arm dispatched; watcher exiting'
        exit 0
    }
    $isTransient = ($Transient | Where-Object { $output -match [regex]::Escape($_) }).Count -gt 0
    if (-not $isTransient) {
        Log ('NON-TRANSIENT refusal, not retrying (exit {0}): {1}' -f $code, $first)
        exit 2
    }
    Log ('transient block (exit {0}), retry in {1}s: {2}' -f $code, $RetrySeconds, $first)
    Start-Sleep -Seconds $RetrySeconds
}
Log 'deadline reached without a successful resume'
exit 3
