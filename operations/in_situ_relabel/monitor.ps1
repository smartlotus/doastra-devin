param([switch]$Once)
& "$PSScriptRoot/entry.ps1" -Action Monitor -Once:$Once
exit $LASTEXITCODE
