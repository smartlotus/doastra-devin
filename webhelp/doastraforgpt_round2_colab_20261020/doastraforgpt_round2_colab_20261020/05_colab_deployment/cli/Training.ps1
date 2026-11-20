param([ValidateSet('status','pause','monitor','resume')][string]$Mode='status')
$ErrorActionPreference='Stop'
$deployRoot=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$linuxDeploy=(& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $deployRoot).Trim()
if ($Mode -eq 'monitor') {
    $projectDirectory=Get-Item -LiteralPath $deployRoot
    while (-not (Test-Path -LiteralPath (Join-Path $projectDirectory.FullName '.git'))) { $projectDirectory=$projectDirectory.Parent; if ($null -eq $projectDirectory) { throw 'Project missing' } }
    $linuxRoot=(& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $projectDirectory.FullName).Trim()
    & wsl.exe -d Ubuntu-24.04 --exec "$linuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -B "$linuxDeploy/cli/monitor.py" --training
} else {
    $script=if ($Mode -eq 'pause') {'training_control.py'} elseif ($Mode -eq 'resume') {'resume_base30.py'} else {'training_status.py'}
    & "$PSScriptRoot/Colab_Round2.ps1" exec -s doastra-r2-b1-cubeplace-t4-20261020 -f "$linuxDeploy/cli/$script" --timeout 60
}
exit $LASTEXITCODE
