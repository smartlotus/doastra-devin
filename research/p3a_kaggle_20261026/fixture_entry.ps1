param([string]$Command, [Parameter(ValueFromRemainingArguments=$true)][string[]]$Rest)
# Pure CPU forwarding fixture: no import, native call or experimental effect.
if ($Rest[1] -eq 'throw') { throw 'Injected pre-model entry failure' }
@{ command=$Command; rest=@($Rest); cwd=(Get-Location).Path; pid=$PID } | ConvertTo-Json -Compress
if ($Rest[1] -eq 'exit23') { exit 23 }
exit 0
