$ErrorActionPreference = 'Stop'
$toolDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$exe = Join-Path $toolDir 'dist\C2CControl.exe'
if (-not (Test-Path -LiteralPath $exe)) { throw "EXE not found: $exe" }

$desktop = [Environment]::GetFolderPath('DesktopDirectory')
$shortcutPath = Join-Path $desktop 'Codex ChatGPT Control.lnk'
$shell = New-Object -ComObject WScript.Shell
$shortcut = $shell.CreateShortcut($shortcutPath)
$shortcut.TargetPath = $exe
$shortcut.Arguments = '--keep'
$shortcut.WorkingDirectory = $toolDir
$shortcut.IconLocation = "$exe,0"
$shortcut.Description = 'Start, stop, and test the doastraforgpt ChatGPT connection'
$shortcut.Save()
Write-Output $shortcutPath
