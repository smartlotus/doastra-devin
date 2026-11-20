param([Parameter(ValueFromRemainingArguments=$true)][string[]]$CliArguments)
$ErrorActionPreference = 'Stop'
$deploymentRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$projectDirectory = Get-Item -LiteralPath $deploymentRoot
while (-not (Test-Path -LiteralPath (Join-Path $projectDirectory.FullName '.git'))) {
    $projectDirectory = $projectDirectory.Parent
    if ($null -eq $projectDirectory) { throw 'Cannot locate this project Git root.' }
}
$projectRoot = $projectDirectory.FullName
$linuxRoot = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $projectRoot).Trim()
$linuxDeployment = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $deploymentRoot).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxRoot -or -not $linuxDeployment) { throw 'Cannot resolve project paths in Ubuntu WSL.' }
& wsl.exe -d Ubuntu-24.04 --cd $linuxRoot --exec "$linuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -B "$linuxDeployment/cli/entry.py" @CliArguments
exit $LASTEXITCODE
