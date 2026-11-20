param([Parameter(ValueFromRemainingArguments=$true)][string[]]$CliArguments)
$ErrorActionPreference = 'Stop'
$taskRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$taskLinuxRoot = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $taskRoot).Trim()
if ($LASTEXITCODE -ne 0 -or -not $taskLinuxRoot) { throw 'Cannot resolve the project WSL path.' }
& wsl.exe -d Ubuntu-24.04 --cd $taskLinuxRoot --exec "$taskLinuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -B -m scripts.colab_cli_20261020.timing_cli @CliArguments
exit $LASTEXITCODE
