param([Parameter(ValueFromRemainingArguments=$true)][string[]]$CliArguments)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$linuxRoot = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $projectRoot).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxRoot) { throw 'Cannot resolve the project in Ubuntu WSL.' }
& wsl.exe -d Ubuntu-24.04 --cd $linuxRoot --exec "$linuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -B "$linuxRoot/scripts/colab_cli_20261020/cli.py" @CliArguments
exit $LASTEXITCODE
