$ErrorActionPreference='Stop'
$root='C:\Users\28389\Desktop\doastraforgpt'
$run=Join-Path $root 'runs\student_campaign_20260910_095428_89133ce2'
$out=$PSScriptRoot
if(Test-Path -LiteralPath (Join-Path $out 'evidence_snapshot.json')){throw 'Snapshot exists; preserve it and create a new version for a later cutoff.'}
$hashes=@{}
function Read-Evidence([string]$path){
 $resolved=[IO.Path]::GetFullPath($path)
 if(-not $resolved.StartsWith($root+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'Evidence path outside project'}
 $hashes[$resolved.Substring($root.Length+1)]=(Get-FileHash -LiteralPath $resolved -Algorithm SHA256).Hash.ToLower()
 return Get-Content -LiteralPath $resolved -Raw|ConvertFrom-Json
}
$heartbeat=Read-Evidence (Join-Path $run 'heartbeat.json')
$manifest=Read-Evidence (Join-Path $run 'manifest.json')
$stages=@()
foreach($dir in (Get-ChildItem -LiteralPath $run -Directory)){
 $terminal=Join-Path $dir.FullName 'terminal.json';$gate=Join-Path $dir.FullName 'gate.json'
 if(Test-Path -LiteralPath $terminal){
  $v=Read-Evidence $terminal
  $stages+=[pscustomobject]@{stage=$dir.Name;status=$v.status;updates=$v.updates;checkpoint=$v.checkpoint;validation_l1=$v.validation_l1}
 }elseif(Test-Path -LiteralPath $gate){
  $v=Read-Evidence $gate
  $stages+=[pscustomobject]@{stage=$dir.Name;verdict=$v.verdict;successes=$v.successes;valid=$v.valid;observed=$v.observed}
 }
}
$regional=@();$training=@()
foreach($seed in @(101,202)){
 foreach($group in @('current_support','random','stratified')){
  $g=Read-Evidence (Join-Path $run ('eval_'+$group+'_'+$seed+'\gate.json'))
  if($g.verdict -ne 'PASS'){throw 'Incomplete block'}
  $path=Join-Path $g.analysis 'episodes.csv'
  if(-not ([IO.Path]::GetFullPath($path)).StartsWith($root+'\',[StringComparison]::OrdinalIgnoreCase)){throw 'CSV outside project'}
  $hashes[$path.Substring($root.Length+1)]=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash.ToLower()
  $rows=@(Import-Csv -LiteralPath $path)
  $vv=@($rows|Where-Object {$_.valid -eq 'True'})
  $ss=@($vv|Where-Object {$_.success -eq 'True'})
  if($rows.Count -ne $g.observed -or $vv.Count -ne $g.valid -or $ss.Count -ne $g.successes){throw 'CSV/gate mismatch'}
  foreach($mode in @('act_a0','act_a2')){
   foreach($region in @('home','interp10','train20','extra30')){
    $part=@($vv|Where-Object{
     $reg=if($_.condition -eq 'home'){'home'}elseif($_.condition -match '010$'){'interp10'}elseif($_.condition -match '020$'){'train20'}else{'extra30'}
     $_.variant -eq $mode -and $reg -eq $region
    })
    $success=@($part|Where-Object {$_.success -eq 'True'}).Count
    $regional+=[pscustomobject]@{training_seed=$seed;group=$group;mode=$mode;region=$region;successes=$success;valid=$part.Count;pooled_rate=$success/$part.Count}
   }
  }
  $t=Read-Evidence (Join-Path $run ('train_'+$group+'_'+$seed+'\terminal.json'))
  $tm=Read-Evidence (Join-Path $run ('train_'+$group+'_'+$seed+'\manifest.json'))
  $training+=[pscustomobject]@{group=$group;seed=$seed;updates=$t.updates;selected_checkpoint=$t.checkpoint;validation_l1=$t.validation_l1;training_ids=$tm.ids}
 }
}
$regional|Export-Csv -LiteralPath (Join-Path $out 'region_counts.csv') -NoTypeInformation -Encoding utf8
[ordered]@{
 created_utc=[DateTime]::UtcNow.ToString('o')
 source_run=$run
 campaign_terminal_exists=(Test-Path -LiteralPath (Join-Path $run 'terminal.json'))
 observed_heartbeat=$heartbeat
 completed_stage_receipts=$stages
 included_comparison_blocks=@(101,202)
 excluded_comparisons='Incomplete seed-303 block; no partial random/303 results included.'
 training=$training
 audit_scope='Completed analysis CSV counts checked against stage gates. This planning snapshot does not rerun full raw-trajectory or checkpoint verification.'
 proposed_plan='NEXT_STAGE_RESEARCH_PLAN.md'
}|ConvertTo-Json -Depth 12|Set-Content -LiteralPath (Join-Path $out 'evidence_snapshot.json') -Encoding utf8
$hashes|ConvertTo-Json -Depth 4|Set-Content -LiteralPath (Join-Path $out 'input_sha256.json') -Encoding utf8
Write-Output ("Snapshot saved; regional rows="+$regional.Count+"; completed matched blocks=2")

