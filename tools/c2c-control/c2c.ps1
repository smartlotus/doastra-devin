param([Parameter(ValueFromRemainingArguments = $true)][string[]]$C2CArguments)
$ErrorActionPreference = 'Stop'
$taskRoot = Split-Path -Parent (Split-Path -Parent $PSScriptRoot)
$taskState = Join-Path $taskRoot '.runtime\c2c-connection'
$taskProfile = Split-Path -Parent (Split-Path -Parent $taskRoot)
$taskCli = Join-Path $taskProfile 'codex-with-chatgpt\bin\c2c.js'
if (-not (Test-Path -LiteralPath (Join-Path $taskState 'tunnels\422414d348a0.json'))) { throw 'Controller connection state is not initialized.' }
$taskOldState = $env:C2C_STATE_DIR
try {
    $env:C2C_STATE_DIR = $taskState
    if ($C2CArguments.Count -gt 0 -and $C2CArguments[0] -in @('status','start','stop','reconnect')) {
        & node (Join-Path $PSScriptRoot 'dist\connection-runtime.mjs') $C2CArguments[0] $taskRoot $taskCli '422414d348a0' 'https://c2c-doastraforgpt.doforastra.cc.cd'
    } else {
        & node $taskCli @C2CArguments -w $taskRoot
    }
    $taskCode = $LASTEXITCODE
} finally {
    if ($null -eq $taskOldState) { Remove-Item Env:C2C_STATE_DIR -ErrorAction SilentlyContinue } else { $env:C2C_STATE_DIR = $taskOldState }
}
exit $taskCode
