param([int]$OwnerPid, [int]$Port, [string]$Workspace, [string]$Cli)
$ErrorActionPreference = 'Stop'
try {
    $taskOwner = if ($OwnerPid -gt 0) { Get-Process -Id $OwnerPid -ErrorAction SilentlyContinue } else { $null }
    $taskNodes = @(Get-CimInstance Win32_Process -Filter "Name='node.exe'" -Property ProcessId,CommandLine)
    $taskExpectedEntry = Join-Path (Split-Path -Parent (Split-Path -Parent $Cli)) 'dist\cli\index.js'
    $taskMatches = @($taskNodes | Where-Object {
        if ([string]::IsNullOrWhiteSpace($_.CommandLine)) { return $false }
        $taskTokens = @([regex]::Matches($_.CommandLine, '"[^"]*"|\S+') | ForEach-Object { $_.Value.Trim('"') })
        $taskServe = [array]::IndexOf($taskTokens, 'serve')
        $taskWorkspace = [array]::IndexOf($taskTokens, '--workspace')
        $taskTokens.Count -gt 1 -and $taskTokens[1] -eq $taskExpectedEntry -and $taskServe -eq 2 -and
            $taskWorkspace -ge 0 -and ($taskWorkspace + 1) -lt $taskTokens.Count -and
            $taskTokens[$taskWorkspace + 1] -eq $Workspace
    } | ForEach-Object { $_.ProcessId })
    $taskListeners = if ($Port -gt 0) {
        # netstat reads the TCP table without loading the slow NetTCPIP provider.
        $taskTcp = @(& "$env:SystemRoot\System32\netstat.exe" -ano)
        if ($LASTEXITCODE -ne 0) { throw 'TCP ownership inspection failed' }
        @($taskTcp | ForEach-Object {
            $fields = $_.Trim() -split '\s+'
            if ($fields.Count -eq 5 -and $fields[0] -eq 'TCP' -and
                $fields[3] -eq 'LISTENING' -and $fields[1] -match (':' + $Port + '$')) {
                [int]$fields[4]
            }
        })
    } else { @() }
    [pscustomobject]@{
        ok = $true
        process = if ($taskOwner) { [pscustomobject]@{
            id = $taskOwner.Id; name = $taskOwner.ProcessName + '.exe'
            createdAt = if ($taskOwner.StartTime) { $taskOwner.StartTime.ToUniversalTime().ToString('o') } else { $null }
        } } else { $null }
        bridgePids = @($taskMatches); listenerPids = @($taskListeners)
    } | ConvertTo-Json -Depth 4 -Compress
} catch {
    [pscustomobject]@{ok=$false;error=$_.Exception.Message} | ConvertTo-Json -Compress
    exit 1
}
