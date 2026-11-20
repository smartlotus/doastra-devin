param([string]$Operation = "status", [int]$WallSeconds = 604800)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent (Split-Path -Parent (Split-Path -Parent (Split-Path -Parent $PSScriptRoot)))
Set-Location -LiteralPath $ProjectRoot
& 'C:/Users/28389/anaconda3/python.exe' -B (Join-Path $ProjectRoot 'reports/three_lines_completion_20261104/act/finite_chain/program.py') $Operation --wall-seconds $WallSeconds
exit $LASTEXITCODE
