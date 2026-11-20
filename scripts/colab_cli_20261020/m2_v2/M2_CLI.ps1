param([Parameter(ValueFromRemainingArguments=$true)][string[]]$CliArguments)
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$linuxRoot = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $taskRoot).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxRoot) { throw 'Cannot resolve the M1 project in WSL.' }
& wsl.exe -d Ubuntu-24.04 --cd $linuxRoot --exec "$linuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -B -m scripts.colab_cli_20261020.m2_v2.m2_cli @CliArguments
exit $LASTEXITCODE
