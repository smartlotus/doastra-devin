# Thin, opt-in request boundary instrumentation. Dot-sourcing performs no work.
# Not a launcher: no WMI, retries, worker spawn, runtime selection or credentials.
function Invoke-P3ARequestEvidence {
    [CmdletBinding()]
    param(
        [Parameter(Mandatory=$true)][string]$Request,
        [Parameter(Mandatory=$true)][string]$EntryScript,
        [Parameter(Mandatory=$true)][string]$EvidenceDirectory
    )
    $ErrorActionPreference = 'Stop'
    $Project = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
    $Allowed = [IO.Path]::GetFullPath((Join-Path $Project 'reports/p3a_kaggle_20261026')) + [IO.Path]::DirectorySeparatorChar
    $Destination = [IO.Path]::GetFullPath($EvidenceDirectory)
    if (-not $Destination.StartsWith($Allowed, [StringComparison]::OrdinalIgnoreCase)) { throw 'Evidence must stay in P3A department report directory' }
    # Existing directories are not resumed or overwritten.
    if (Test-Path -LiteralPath $Destination) { throw 'Evidence identity already exists' }
    $null = New-Item -ItemType Directory -Path $Destination
    function Write-Receipt([string]$Name, $Value) {
        $Bytes = [Text.UTF8Encoding]::new($false).GetBytes(($Value | ConvertTo-Json -Depth 10))
        $Stream = [IO.File]::Open((Join-Path $Destination $Name), [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
        try { $Stream.Write($Bytes, 0, $Bytes.Length); $Stream.Flush($true) } finally { $Stream.Dispose() }
    }
    function File-Sha256([string]$Path) {
        $Hasher = [Security.Cryptography.SHA256]::Create()
        $InputFile = [IO.File]::OpenRead($Path)
        try { return ([BitConverter]::ToString($Hasher.ComputeHash($InputFile))).Replace('-', '').ToLowerInvariant() } finally { $InputFile.Dispose(); $Hasher.Dispose() }
    }
    $Current = [Diagnostics.Process]::GetCurrentProcess()
    $Identity = @{ pid=$PID; created_utc=$Current.StartTime.ToUniversalTime().ToString('o'); executable=$Current.MainModule.FileName; observed_utc=[DateTime]::UtcNow.ToString('o') }
    $Before = Get-Location
    $Stage = 'request_read'
    $Code = 1
    Write-Receipt 'BOOTSTRAP_STARTED.json' @{ identity=$Identity; request=$Request; entry=$EntryScript; cwd=$Before.Path; status='ENTERED_NOT_WORKER_ACCEPTED' }
    try {
        # Narrow development use: never consume or mutate a closed run's request.
        $RequestPath = [IO.Path]::GetFullPath($Request)
        if (-not $RequestPath.StartsWith($Allowed, [StringComparison]::OrdinalIgnoreCase)) { throw 'Only a new department request is accepted' }
        $Raw = Get-Content -LiteralPath $RequestPath -Raw
        $Stage = 'request_parse'
        $Spec = $Raw | ConvertFrom-Json
        $Stage = 'request_validate'
        if ($Spec.module -isnot [string] -or [string]::IsNullOrWhiteSpace($Spec.module) -or $Spec.args -isnot [Array]) { throw 'Request requires string module and an argument array' }
        foreach ($Value in $Spec.args) { if ($Value -isnot [string]) { throw 'Request arguments must be strings' } }
        $WorkerArguments = @($Spec.args | ForEach-Object { [string]$_ })
        $Stage = 'entry_validate'
        $Entry = [IO.Path]::GetFullPath($EntryScript)
        if (-not $Entry.StartsWith(($Project + [IO.Path]::DirectorySeparatorChar), [StringComparison]::OrdinalIgnoreCase) -or -not (Test-Path -LiteralPath $Entry -PathType Leaf)) { throw 'Entry must be an existing project script' }
        $Stage = 'cwd'
        Set-Location -LiteralPath $Project
        Write-Receipt 'REQUEST_ACCEPTED.json' @{ identity=$Identity; module=$Spec.module; args=$WorkerArguments; request_sha256=(File-Sha256 $RequestPath); entry_sha256=(File-Sha256 $Entry); cwd=$Project }
        $Stage = 'entry_call'
        $global:LASTEXITCODE = 0
        & $Entry fte-module ([string]$Spec.module) @WorkerArguments *> (Join-Path $Destination 'entry.log')
        $Code = [int]$LASTEXITCODE
        Write-Receipt 'BOOTSTRAP_EXIT.json' @{ identity=$Identity; stage=$Stage; exit_code=$Code; status='ENTRY_RETURNED_NOT_WORKER_ACCEPTANCE' }
    } catch {
        $Code = 1
        Write-Receipt 'BOOTSTRAP_ERROR.json' @{ identity=$Identity; stage=$Stage; exit_code=$Code; exception_type=$_.Exception.GetType().FullName; message=$_.Exception.Message; status='BOUNDARY_FAILURE_NOT_SCIENTIFIC_RESULT' }
    } finally {
        Set-Location -LiteralPath $Before.Path
    }
    return $Code
}

