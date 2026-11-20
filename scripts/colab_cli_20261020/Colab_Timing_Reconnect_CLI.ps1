param([Parameter(ValueFromRemainingArguments=$true)][string[]]$CliArguments)
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$taskLinuxRoot = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $taskRoot).Trim()
if ($LASTEXITCODE -ne 0 -or -not $taskLinuxRoot) { throw 'Cannot resolve project path in WSL.' }
& wsl.exe -d Ubuntu-24.04 --cd $taskLinuxRoot --exec "$taskLinuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -B -m scripts.colab_cli_20261020.timing_reconnect_cli @CliArguments
exit $LASTEXITCODE
