param([Parameter(Mandatory=$true)][string]$Binding,[Parameter(Mandatory=$true)][string]$Ticket)
$ErrorActionPreference='Stop'
$taskRoot=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
function LinuxPath([string]$p) {
  $absolute=(Resolve-Path -LiteralPath $p).Path.Replace('\','/')
  return '/mnt/'+$absolute.Substring(0,1).ToLower()+$absolute.Substring(2)
}
$linuxRoot=LinuxPath $taskRoot
$bindingPath=LinuxPath $Binding
$ticketPath=LinuxPath $Ticket
Write-Host 'Starting the exact admitted finite case. This window owns the controller until closeout.'
& wsl.exe -d Ubuntu-24.04 --cd $linuxRoot --exec "$linuxRoot/.runtime/colab_cli_20261020/venv/bin/python" -B "$linuxRoot/scripts/colab_maintenance_20261021/execution/controller.py" --binding $bindingPath --ticket $ticketPath
if ($LASTEXITCODE -ne 0) { throw 'Case controller ended nonzero; inspect the exact attempt directory.' }
Write-Host 'Controller returned. Read FINAL_ACCEPTANCE and release receipts before claiming success.'
