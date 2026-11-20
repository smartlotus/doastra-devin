param([Parameter(Mandatory=$true)][string]$Request)
$ErrorActionPreference = 'Stop'
$ProjectRoot = Split-Path -Parent $PSScriptRoot
# Observational receipts only: no retry, lock, STOP, request or worker-state writes.
$BootstrapProcess = [Diagnostics.Process]::GetCurrentProcess()
$BootstrapIdentity = @{
    pid=$PID
    created_utc=$BootstrapProcess.StartTime.ToUniversalTime().ToString('o')
    executable=$BootstrapProcess.MainModule.FileName
    project_root=$ProjectRoot
}
$BootstrapStem = $Request + '.bootstrap.' + $PID + '.' + $BootstrapProcess.StartTime.ToUniversalTime().Ticks
function Write-BootstrapReceipt([string]$Kind, $Details) {
    try {
        $Record = @{ identity=$BootstrapIdentity; observed_utc=[DateTime]::UtcNow.ToString('o'); stage=$BootstrapStage; details=$Details }
        $Bytes = [Text.UTF8Encoding]::new($false).GetBytes(($Record | ConvertTo-Json -Depth 6))
        $Stream = [IO.File]::Open(($BootstrapStem + '.' + $Kind + '.json'), [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
        try { $Stream.Write($Bytes,0,$Bytes.Length); $Stream.Flush($true) } finally { $Stream.Dispose() }
    } catch {
        # Telemetry failure must not replace the original dispatch/control behavior.
        [Console]::Error.WriteLine('BOOTSTRAP_RECEIPT_UNAVAILABLE: ' + $_.Exception.Message)
    }
}
$BootstrapStage = 'request_read_parse'
Write-BootstrapReceipt 'started' @{ status='HELPER_ENTERED_NOT_WORKER_ACCEPTED'; cwd=(Get-Location).Path }
try {
    $Spec = Get-Content -LiteralPath $Request -Raw | ConvertFrom-Json
    $BootstrapStage = 'argument_conversion'
    $WorkerArgs = @($Spec.args | ForEach-Object { [string]$_ })
    $BootstrapStage = 'cwd'
    Set-Location -LiteralPath $ProjectRoot
    $BootstrapStage = 'entry_call'
    & (Join-Path $PSScriptRoot 'run.ps1') fte-module ([string]$Spec.module) @WorkerArgs *> ([string]$Spec.log)
    $BootstrapExitCode = $LASTEXITCODE
    Write-BootstrapReceipt 'exit' @{ status='ENTRY_RETURNED_NOT_WORKER_ACCEPTANCE'; exit_code=$BootstrapExitCode }
} catch {
    Write-BootstrapReceipt 'error' @{ status='HELPER_FAILURE_NOT_SCIENTIFIC_RESULT'; exception_type=$_.Exception.GetType().FullName; message=$_.Exception.Message }
    throw
}
exit $BootstrapExitCode
