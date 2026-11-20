param([ValidateSet('status','qualify-start','qualify-resume','monitor','collect','pause')][string]$Mode='status')
$ErrorActionPreference='Stop'
$deploymentRoot=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$projectDirectory=Get-Item -LiteralPath $deploymentRoot
while (-not (Test-Path -LiteralPath (Join-Path $projectDirectory.FullName '.git'))) {
    $projectDirectory=$projectDirectory.Parent
    if ($null -eq $projectDirectory) { throw 'Cannot locate project root.' }
}
$linuxRoot=(& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $projectDirectory.FullName).Trim()
$linuxDeployment=(& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $deploymentRoot).Trim()
if ($Mode -eq 'monitor' -or $Mode -eq 'collect') {
    if ($Mode -eq 'collect') {
        & "$PSScriptRoot/Colab_Round2.ps1" exec -s doastra-r2-b1-cubeplace-t4-20261020 -f "$linuxDeployment/cli/export_receipts.py" --timeout 90
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }
    $scriptName=if ($Mode -eq 'monitor') {'monitor.py'} else {'fetch_export.py'}
    & wsl.exe -d Ubuntu-24.04 --cd $linuxRoot --exec "$linuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -B "$linuxDeployment/cli/$scriptName"
} else {
    & "$PSScriptRoot/Colab_Round2.ps1" exec -s doastra-r2-b1-cubeplace-t4-20261020 -f "$linuxDeployment/cli/qualify_b1.py" --env "DOASTRA_B1_MODE=$Mode" --timeout 360
}
exit $LASTEXITCODE
