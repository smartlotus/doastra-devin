# Copy this planning package into a NEW project plans directory.
# No run launch, Git command, provider call or old-file overwrite is performed.
[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ProjectRoot,
    [string]$SourceRoot = $PSScriptRoot,
    [string]$FolderName = '20261107_ab_research_v1'
)
$ErrorActionPreference = 'Stop'
if ($FolderName -notmatch '^[A-Za-z0-9_-]+$') { throw 'Unsafe folder name.' }
$source = [IO.Path]::GetFullPath($SourceRoot)
$project = [IO.Path]::GetFullPath($ProjectRoot)
if (-not (Test-Path -LiteralPath (Join-Path $project '.ops/PROJECT.md') -PathType Leaf)) {
    throw 'Project marker .ops/PROJECT.md missing. Confirm the real project root.'
}
$manifestPath = Join-Path $source 'SHA256SUMS.json'
if (-not (Test-Path -LiteralPath $manifestPath -PathType Leaf)) { throw 'Package manifest missing.' }
$manifest = Get-Content -LiteralPath $manifestPath -Raw -Encoding UTF8 | ConvertFrom-Json
$target = Join-Path (Join-Path $project 'plans') $FolderName
if (Test-Path -LiteralPath $target) { throw 'Target exists. Refusing to overwrite any existing plan.' }
$prefix = $source.TrimEnd([IO.Path]::DirectorySeparatorChar) + [IO.Path]::DirectorySeparatorChar
foreach ($entry in $manifest.files) {
    $relative = [string]$entry.path
    if ([IO.Path]::IsPathRooted($relative) -or $relative -match '(^|[\\/])\.\.([\\/]|$)') { throw 'Unsafe manifest path.' }
    $inputPath = [IO.Path]::GetFullPath((Join-Path $source $relative))
    if (-not $inputPath.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) { throw 'Input escapes package.' }
    if (-not (Test-Path -LiteralPath $inputPath -PathType Leaf)) { throw "Missing input: $relative" }
    if ((Get-FileHash -LiteralPath $inputPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) {
        throw "Hash mismatch: $relative"
    }
}
New-Item -ItemType Directory -Path $target | Out-Null
foreach ($entry in $manifest.files) {
    $inputPath = Join-Path $source $entry.path
    $outputPath = Join-Path $target $entry.path
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $outputPath) | Out-Null
    Copy-Item -LiteralPath $inputPath -Destination $outputPath
    if ((Get-FileHash -LiteralPath $outputPath -Algorithm SHA256).Hash.ToLowerInvariant() -ne $entry.sha256) {
        throw "Copy verification failed: $($entry.path). No experiment was launched."
    }
}
Copy-Item -LiteralPath $manifestPath -Destination (Join-Path $target 'SHA256SUMS.json')
Write-Output "PLANNING_PACKAGE_COPIED: $target"
Write-Output 'No .ops, run state, Git index, provider, training or submission was modified.'
Write-Output 'Next: read START_HERE.md and delegate only the bounded first CPU batch.'
