param(
    [Parameter(Mandatory=$true)][ValidateSet('copy','capture')][string]$Action,
    [Parameter(Mandatory=$true)][string]$TaskId,
    [string]$ConversationUrl,
    [string]$ObservedModel
)
$ErrorActionPreference = 'Stop'
$taskRoot = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
if ($TaskId -notmatch '^[a-zA-Z0-9][a-zA-Z0-9_-]{0,79}$') { throw 'Invalid task id' }
$taskPacket = Join-Path $taskRoot ('webhelp/chatgpt_review/' + $TaskId)
$taskHelper = Join-Path $PSScriptRoot 'workflow.py'
if ($Action -eq 'copy') {
    $taskPrompt = Get-Content -LiteralPath (Join-Path $taskPacket 'prompt.md') -Raw -Encoding UTF8
    Set-Clipboard -Value $taskPrompt
    Write-Output "Prompt copied for $TaskId. No browser message sent."
} else {
    if (-not $ConversationUrl -or -not $ObservedModel) { throw 'ConversationUrl and ObservedModel are required' }
    $taskAnswer = Get-Clipboard -Raw
    if (-not $taskAnswer) { throw 'Clipboard has no text response' }
    $taskCopy = Join-Path $taskPacket 'copied_answer.txt'
    # Exclusive creation keeps an earlier copied response recoverable.
    $taskBytes = [Text.UTF8Encoding]::new($false).GetBytes($taskAnswer)
    $taskStream = [IO.File]::Open($taskCopy,[IO.FileMode]::CreateNew,[IO.FileAccess]::Write)
    try { $taskStream.Write($taskBytes,0,$taskBytes.Length) } finally { $taskStream.Dispose() }
    & python $taskHelper capture --id $TaskId --input ('webhelp/chatgpt_review/' + $TaskId + '/copied_answer.txt') --url $ConversationUrl --model $ObservedModel
    if ($LASTEXITCODE -ne 0) { throw 'Capture refused; copied answer is preserved for diagnosis' }
}
