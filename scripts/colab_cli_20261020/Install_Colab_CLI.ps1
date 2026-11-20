$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../..')).Path
$linuxRoot = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $projectRoot).Trim()
if ($LASTEXITCODE -ne 0) { throw 'Ubuntu-24.04 WSL is required.' }
$venvPath = "$linuxRoot/.runtime/colab_cli_20261020/venv"
if (Test-Path -LiteralPath (Join-Path $projectRoot '.runtime/colab_cli_20261020/venv')) {
    throw 'CLI environment already exists; inspect it instead of reinstalling automatically.'
}
& wsl.exe -d Ubuntu-24.04 --exec python3 -m venv $venvPath
if ($LASTEXITCODE -ne 0) { throw 'CLI venv creation failed.' }
& wsl.exe -d Ubuntu-24.04 --exec env "PIP_CACHE_DIR=$linuxRoot/.runtime/colab_cli_20261020/cache/pip" "$venvPath/bin/python" -m pip install --disable-pip-version-check -r "$linuxRoot/scripts/colab_cli_20261020/requirements-cli.lock"
if ($LASTEXITCODE -ne 0) { throw 'CLI dependency installation failed; preserve the environment for diagnosis.' }
& wsl.exe -d Ubuntu-24.04 --exec "$venvPath/bin/python" -m pip check
exit $LASTEXITCODE
