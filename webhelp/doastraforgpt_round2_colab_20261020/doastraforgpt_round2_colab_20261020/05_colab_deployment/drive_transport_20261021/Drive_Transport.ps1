param([Parameter(ValueFromRemainingArguments=$true)][string[]]$TransportArguments)
$ErrorActionPreference = 'Stop'
$projectRoot = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../../../..')).Path
if (-not (Test-Path -LiteralPath (Join-Path $projectRoot '.git'))) { throw 'Project root not resolved.' }
$privatePath = Join-Path $projectRoot '.runtime/drive_transport_20261021/private'
New-Item -ItemType Directory -Path $privatePath -Force | Out-Null
$identitySid = [System.Security.Principal.WindowsIdentity]::GetCurrent().User.Value
& icacls.exe $privatePath /inheritance:r /grant:r "*${identitySid}:(OI)(CI)F" '*S-1-5-18:(OI)(CI)F' '*S-1-5-32-544:(OI)(CI)F' | Out-Null
if ($LASTEXITCODE -ne 0) { throw 'Cannot protect task-private credential directory.' }
$linuxRoot = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $projectRoot).Trim()
if ($LASTEXITCODE -ne 0 -or -not $linuxRoot) { throw 'Existing Ubuntu WSL unavailable.' }
$pathOptions = @('--client-json','--source','--output','--short-token','--manifest')
for ($i=0; $i -lt $TransportArguments.Count-1; $i++) {
    if ($TransportArguments[$i] -in $pathOptions) {
        $resolved = [System.IO.Path]::GetFullPath($TransportArguments[$i+1])
        $mapped = (& wsl.exe -d Ubuntu-24.04 --exec wslpath -u $resolved).Trim()
        if ($LASTEXITCODE -ne 0 -or -not $mapped) { throw 'Cannot map explicit file path.' }
        $TransportArguments[$i+1] = $mapped
    }
}
$relativeScript = 'webhelp/doastraforgpt_round2_colab_20261020/doastraforgpt_round2_colab_20261020/05_colab_deployment/drive_transport_20261021/drive_transport.py'
& wsl.exe -d Ubuntu-24.04 --cd $linuxRoot --exec "$linuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -u -B "$linuxRoot/$relativeScript" @TransportArguments
exit $LASTEXITCODE
