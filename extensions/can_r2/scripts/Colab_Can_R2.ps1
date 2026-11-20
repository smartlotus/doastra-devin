param([Parameter(ValueFromRemainingArguments=$true)][string[]]$CliArguments)
$ErrorActionPreference = 'Stop'
$canProjectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$canLinuxRoot = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $canProjectRoot).Trim()
if ($LASTEXITCODE -ne 0 -or -not $canLinuxRoot) { throw 'Cannot resolve Can project in WSL.' }
& wsl.exe -d Ubuntu-24.04 --cd $canLinuxRoot --exec "$canLinuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -B "$canLinuxRoot/extensions/can_r2/scripts/cli.py" @CliArguments
exit $LASTEXITCODE
