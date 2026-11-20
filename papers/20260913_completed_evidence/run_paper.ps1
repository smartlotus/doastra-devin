param([ValidateSet('evidence','polish','render')][string]$Action='render')
$ErrorActionPreference='Stop'
$PaperRoot=$PSScriptRoot
$base='C:\Users\28389\Desktop\doastraforgpt'
# Reuse the existing launcher's containment/cache setup, without changing that frozen file.
$launcher=Get-Content -LiteralPath (Join-Path $base 'scripts\run.ps1') -Raw
$start=$launcher.IndexOf('$ErrorActionPreference')
$end=$launcher.IndexOf('if ($Command -eq "test")')
if($start -lt 0 -or $end -lt $start){throw 'Launcher setup changed; review before rebuilding paper'}
$setup=$launcher.Substring($start,$end-$start).Replace('$ProjectRoot = Split-Path -Parent $PSScriptRoot',"$"+"ProjectRoot = '$base'")
Invoke-Expression $setup
$files=@{evidence='build_evidence.py';polish='polish_figures.py';render='render_manuscript.py'}
& $PythonExe -B (Join-Path $PaperRoot $files[$Action])
exit $LASTEXITCODE

