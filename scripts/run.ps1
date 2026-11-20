param([string]$Command = "status", [Parameter(ValueFromRemainingArguments=$true)][string[]]$Rest)
$ErrorActionPreference = "Stop"
$ProjectRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $ProjectRoot
if ($Command -eq 'b1-campaign-status') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.campaign_status @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-resume-predecessor') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.predecessor_recovery @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-resume-prepared') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.prepared_recovery @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-campaign-batch') {
  if ($Rest.Count -ne 0) { throw 'Fixed B1 batch campaign accepts no scope overrides' }
  & 'C:/Users/28389/anaconda3/python.exe' -u -B -m research.b1_remaining_kaggle_20261025.campaign --batch --campaign (Join-Path $ProjectRoot '.runtime/b1_remaining_kaggle_20261025/formal_batch001')
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-campaign') {
  throw 'B1 formal campaign is not admitted: live stop/release control and draft supervision remain unresolved. See reports/b1_remaining_kaggle_20261025/SDK_DISPATCH_ROLLING_BUDGET_20261026_001.json. Integrate rolling quota and verify STOP/error cleanup before enabling.'
}
if ($Command -eq 'mx-data-transfer') {
  & (Join-Path $ProjectRoot '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe') -B -m research.mx_kaggle_20261025.transfer_data @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'mx-mounted-inputs-prepare') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.mx_kaggle_20261025.prepare_inputs @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'mx-native-transfer') {
  & (Join-Path $ProjectRoot '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe') -B -m research.mx_kaggle_20261025.transfer_native @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'mx-native-readback') {
  if ($Rest.Count -ne 0) { throw 'Fixed native readback accepts no overrides' }
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.mx_kaggle_20261025.restore_native
  exit $LASTEXITCODE
}
if ($Command -eq 'mx-kaggle-environment-prepare') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.mx_kaggle_20261025.prepare @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-reference-check') {
  if ($Rest.Count -ne 0) { throw 'Reference preflight accepts no scope overrides' }
  & (Join-Path $ProjectRoot '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe') -B -m research.b1_remaining_kaggle_20261025.reference_dispatch check
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-reference-dispatch') {
  if ($Rest.Count -ne 2 -or $Rest[0] -ne '--destination') { throw 'Usage: b1-reference-dispatch --destination <fresh-dir>' }
  & (Join-Path $ProjectRoot '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe') -B -m research.b1_remaining_kaggle_20261025.run_reference_probe @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-campaign') {
  if ($Rest.Count -ne 2 -or $Rest[0] -ne '--campaign') { throw 'Usage: b1-campaign --campaign <fresh-dir>' }
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.campaign @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-reference-results') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.observe_mounted_reference @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-reference-accept') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.accept_mounted_reference @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-reference-prepare') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.prepare_mounted_reference @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-reference-package') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.reference_packet @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-predecessor-transport') {
  & (Join-Path $ProjectRoot '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe') -B -m research.b1_remaining_kaggle_20261025.dataset_transport @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-predecessor-package') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.predecessor_packet @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-segment-results') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.segment_collection @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-segment-prepare') {
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.b1_remaining_kaggle_20261025.prepare_unit @Rest
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-cross-kernel-qualify') {
  if ($Rest.Count -ne 0) { throw 'Cross-kernel qualifier001 accepts no scope overrides' }
  & (Join-Path $ProjectRoot '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe') -B -m research.b1_remaining_kaggle_20261025.submit_cross_kernel
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-remaining-qualify') {
  if ($Rest.Count -ne 0) { throw 'Remaining qualifier001 accepts no scope overrides' }
  & (Join-Path $ProjectRoot '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe') -B -m research.b1_remaining_kaggle_20261025.submit_qualification
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-exposure-screen') {
  if ($Rest.Count -ne 0) { throw 'Screen001 accepts no scope overrides' }
  & (Join-Path $ProjectRoot '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe') -B -m research.b1_exposure_screen_20261025.submit_screen
  exit $LASTEXITCODE
}
if ($Command -eq 'b1-exposure-qualify') {
  if ($Rest.Count -ne 0) { throw 'Qualification001 accepts no scope overrides' }
  & (Join-Path $ProjectRoot '.runtime/kaggle_adapter_20261024/venv/Scripts/python.exe') -B -m research.b1_exposure_screen_20261025.submit_qualification
  exit $LASTEXITCODE
}
if ($Command -eq 'act-time-formal36') {
  if ($Rest.Count -ne 1 -or $Rest[0] -notin @('launch','pause','status','monitor','resume')) { throw 'Unsupported ACT-TIME formal36 action' }
  & 'C:/Users/28389/anaconda3/python.exe' -B -m research.act_time_formal_archive_20261024.operator $Rest[0]
  exit $LASTEXITCODE
}
$paths = @{
  HF_HOME=".runtime/cache/hf"; HF_HUB_CACHE=".runtime/cache/hf/hub"
  HF_DATASETS_CACHE=".runtime/cache/datasets"; TORCH_HOME=".runtime/cache/torch"
  TORCH_EXTENSIONS_DIR=".runtime/torch_extensions"; MPLCONFIGDIR=".runtime/matplotlib"
  XDG_CACHE_HOME=".runtime/cache"; TEMP=".runtime/tmp"; TMP=".runtime/tmp"; TMPDIR=".runtime/tmp"
  CUDA_CACHE_PATH=".runtime/cuda"; NUMBA_CACHE_DIR=".runtime/numba"
}
foreach ($key in $paths.Keys) {
  $value = Join-Path $ProjectRoot $paths[$key]
  $check=$value
  while ($check -and $check.Length -ge $ProjectRoot.Length) {
    if (Test-Path -LiteralPath $check) {
      $item=Get-Item -LiteralPath $check -Force
      if (($item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0) {
        throw "Refusing runtime directory through reparse point: $check"
      }
    }
    if ($check -eq $ProjectRoot) { break }
    $check=Split-Path -Parent $check
  }
  New-Item -ItemType Directory -Force -Path $value | Out-Null
  [Environment]::SetEnvironmentVariable($key,$value,"Process")
}
$env:PYTHONDONTWRITEBYTECODE="1"
$env:PYTHONNOUSERSITE="1"
$env:PYTHONUTF8="1"
$env:CUBLAS_WORKSPACE_CONFIG=":4096:8"
$env:HF_HUB_OFFLINE="1"
$env:HF_DATASETS_OFFLINE="1"
$env:PYTHONPATH=Join-Path $ProjectRoot "src"
$PythonExe="C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe"
if (-not (Test-Path -LiteralPath $PythonExe)) { throw "Missing read-only runtime: $PythonExe" }
if ($Command -eq "can-env-prep") {
  if ($Rest.Count -ne 1 -or $Rest[0] -notin @('Launch','Worker','Status','Monitor','Pause','Resume')) { throw 'Unsupported Can environment preparation action' }
  & (Join-Path $ProjectRoot 'operations/can_envprep/entry.ps1') -Action $Rest[0]
} elseif ($Command -eq "smolvla-compact") {
  & (Join-Path $ProjectRoot 'operations/smolvla_compact/entry.ps1') @Rest
} elseif ($Command -eq "smolvla-repair") {
  & $PythonExe -u -B -m research.smolvla_repair_20261018.cli @Rest
} elseif ($Command -eq "readout-supervised-fit") {
  if ($Rest.Count -ne 1 -or $Rest[0] -ne 'run') { throw 'Unsupported saved-endpoint fit action' }
  & $PythonExe -u -B (Join-Path $ProjectRoot 'research/readout_supervised_fit_20261017.py') @Rest
} elseif ($Command -eq "standalone-fte-paper") {
  & $PythonExe -B (Join-Path $ProjectRoot 'research/standalone_fte_20261017.py') @Rest
} elseif ($Command -eq "readout-pilot-meter") {
  if ($Rest.Count -ne 1 -or $Rest[0] -notin @('prepare','run')) { throw 'Unsupported readout pilot metering action' }
  & $PythonExe -u -B (Join-Path $ProjectRoot 'research/readout_pilot_meter_20261017.py') @Rest
} elseif ($Command -eq "readout-formal-pilot") {
  if ($Rest.Count -ne 1 -or $Rest[0] -notin @('prepare','launch','status')) { throw 'Unsupported formal readout pilot action' }
  & $PythonExe -u -B (Join-Path $ProjectRoot 'research/readout_formal_pilot_20261017.py') @Rest
} elseif ($Command -eq "readout-endpoint-eval") {
  if ($Rest.Count -ne 1 -or $Rest[0] -notin @('prepare','engineering','resume-engineering','evaluate')) { throw 'Unsupported endpoint evaluation action' }
  & $PythonExe -u -B (Join-Path $ProjectRoot 'research/readout_endpoint_eval_20261017.py') @Rest
} elseif ($Command -eq "research-n33") {
  if ($Rest.Count -lt 1 -or $Rest[0] -notin @('Prepare','Launch','Pause','Resume','Monitor','Status','Rehearsal','Audit','Tests')) { throw 'Unsupported N33 operator action' }
  if ($Rest.Count -gt 2 -or ($Rest.Count -eq 2 -and $Rest[1] -ne '-Once')) { throw 'No arbitrary research arguments admitted' }
  & (Join-Path $ProjectRoot 'operations/recovery_learning/entry.ps1') -Action $Rest[0] -Once:($Rest.Count -eq 2)
} elseif ($Command -eq "student636-points") {
  if ($Rest.Count -lt 1 -or $Rest[0] -notin @('prepare','validate','admit','launch','pause','resume','status','monitor')) { throw 'Unsupported student636 point-learning action' }
  & $PythonExe -u -B -m research.student636_points_run @Rest
} elseif ($Command -eq "student636-teacher") {
  if ($Rest.Count -lt 1 -or $Rest[0] -notin @('prepare','validate','admit','launch','pause','resume','status','monitor')) { throw 'Unsupported student636-teacher action' }
  & $PythonExe -u -B -m research.student636_teacher @Rest
} elseif ($Command -eq "student-state636") {
  if ($Rest.Count -lt 1 -or $Rest[0] -notin @('prepare','validate','admit','launch','pause','resume','status','monitor')) { throw 'Unsupported student-state636 action' }
  & $PythonExe -u -B -m research.student_state636 @Rest
} elseif ($Command -eq "fte-module") {
  $Module=$Rest[0]
  $Allowed=@('research.skill_recovery.fte_chain','research.skill_recovery.deployment_fit','research.skill_recovery.teacher_feature_bridge','research.skill_recovery.rollout','research.skill_recovery.relabel','research.skill_recovery.truth_state_diagnostic','research.skill_recovery.cycle_control','research.fte_followup.cycle','research.fte_followup.correction','research.fte_followup.replication','research.fte_followup.d_cycle')
  $Allowed += 'research.fte_followup.e2'
  $Allowed += 'research.fte_followup.completion_probe'
  $Allowed += 'research.fte_followup.recovery_validation'
  $Allowed += 'research.p1_closeout.pipeline'
  $Allowed += 'research.p1_closeout.monitor'
  $Allowed += 'research.p1_closeout.rehearsal'
  $Allowed += 'research.synchronized_visual_capture.control'
  $Allowed += 'research.partial_recovery_fit'
  $Allowed += 'research.partial_recovery_eval'
  $Allowed += 'research.action_segment_probe'
  $Allowed += 'research.multiroot_correction'
  $Allowed += 'research.restore_observation'
  $Allowed += 'research.cohort_completion'
  $Allowed += 'research.retention_parent'
  $Allowed += 'research.supplement_schedule'
  $Allowed += 'research.retention_replay'
  $Allowed += 'research.corrective_behavior'
  $Allowed += 'research.readout_endpoint_eval_20261017'
  $Allowed += 'research.readout_newid_replication_20261017'
  $Allowed += 'research.short01_act_smoke_20261017'
  $Allowed += 'research.short01_act_formal_20261017'
  $Allowed += 'research.short01_act_evaluation_20261017'
  $Allowed += 'research.short01_act_recovery_20261017'
  $Allowed += 'research.relative_geometry_20261017'
  $Allowed += 'research.relative_geometry_aligned_20261018'
  $Allowed += 'research.relative_geometry_io_recovery_20261018'
  $Allowed += 'research.geometry_auxiliary_20261018'
  $Allowed += 'research.fixed_control_replay_20261018'
  $Allowed += 'research.temporal_memory_20261018'
  $Allowed += 'research.same_source_demo_20261018'
  $Allowed += 'research.same_source_learning_20261018'
  $Allowed += 'research.spatial_projection_pilot_20261018'
  $Allowed += 'research.outcome_refinement_20261018.qualification'
  $Allowed += 'research.outcome_refinement_20261018.recovery'
  $Allowed += 'research.outcome_resource_20261018.measurement'
  $Allowed += 'research.outcome_campaign_20261018.campaign'
  $Allowed += 'research.state_robust_visual_control_20261018.recovery_qualification'
  $Allowed += 'research.state_robust_visual_control_20261018.recovery_train'
  $Allowed += 'research.state_robust_visual_control_20261018.recovery_evaluation'
  $Allowed += 'research.teacher_task_screen_20261019'
  $Allowed += 'research.q1_sync.cli'
  $Allowed += 'research.matched_labeler.cli'
  $Allowed += 'research.matched_labeler_science.cli'
  $Allowed += 'research.single_root_labeler.cli'
  $Allowed += 'research.standard_reset_labeler.cli'
  $Allowed += 'research.branch2_cubelift.control'
  $Allowed += 'research.p3a_data_scale.cli'
  $Allowed += 'research.p3a_reentry_v3'
  $Allowed += 'research.p3a_campaign_v3'
  $Allowed += 'research.p3a_entry_revision_v3'
  $Allowed += 'research.p3a_prod_integration_v1.entry'
  $Allowed += 'research.p3a_minimal_json_producer_v1.cli'
  if ($Module -notin $Allowed) { throw "Unsupported FTE module: $Module" }
  & $PythonExe -u -B -m $Module @($Rest | Select-Object -Skip 1)
} elseif ($Command -eq "teacher-state-effect") {
  if ($Rest.Count -lt 1 -or $Rest[0] -notin @('launch','status')) { throw 'Unsupported teacher-state-effect action' }
  if ($Rest[0] -eq 'launch' -and ($Rest -notcontains '--confirm' -or $Rest[$Rest.IndexOf('--confirm') + 1] -ne 'Q1_TEACHER_STATE_20261014')) { throw 'Q1 confirmation token required' }
  & $PythonExe -u -B -m research.teacher_state_effect.qualify @Rest
} elseif ($Command -eq "teacher-state-effect-q2") {
  if ($Rest.Count -lt 1 -or $Rest[0] -notin @('launch','status')) { throw 'Unsupported teacher-state-effect-q2 action' }
  if ($Rest[0] -eq 'launch' -and ($Rest -notcontains '--confirm' -or $Rest[$Rest.IndexOf('--confirm') + 1] -ne 'Q2_TEACHER_STATE_20261014')) { throw 'Q2 confirmation token required' }
  & $PythonExe -u -B -m research.teacher_state_effect.q2 @Rest
} elseif ($Command -eq "fte-continuation") {
  & $PythonExe -u -B (Join-Path $PSScriptRoot 'fte_continue.py') @Rest
} elseif ($Command -eq "fte-rehearsal") {
  & $PythonExe -u -B (Join-Path $PSScriptRoot 'fte_gpu_rehearsal.py') @Rest
} elseif ($Command -eq "fte-tests") {
  $env:PYTHONPATH="$ProjectRoot;$(Join-Path $ProjectRoot 'src')"
  & $PythonExe -B -m pytest tests/skill_recovery -q -p no:cacheprovider --basetemp .runtime/fte_pytest_20261008 @Rest
} elseif ($Command -eq "fte-monitor") {
  & $PythonExe -B (Join-Path $PSScriptRoot 'rbc_monitor.py') @Rest
} elseif ($Command -eq "n3") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n3_pipeline.py") @Rest
} elseif ($Command -eq "n3-monitor") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n3_monitor.py") @Rest
} elseif ($Command -eq "n4") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n4_pipeline.py") @Rest
} elseif ($Command -eq "n4-monitor") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n4_monitor.py") @Rest
} elseif ($Command -eq "n5") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n5_pipeline.py") @Rest
} elseif ($Command -eq "n5-monitor") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n5_monitor.py") @Rest
} elseif ($Command -eq "n6") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6_pipeline.py") @Rest
} elseif ($Command -eq "n6-monitor") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6_monitor.py") @Rest
} elseif ($Command -eq "n6b") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6b_diffusion_eval.py") @Rest
} elseif ($Command -eq "n6c") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6c_batched_eval.py") @Rest
} elseif ($Command -eq "n6c-monitor") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6c_monitor.py") @Rest
} elseif ($Command -eq "n6d") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6c_batched_eval.py") --config (Join-Path $PSScriptRoot "..\configs\n6d_highpower.json") --run (Join-Path $PSScriptRoot "..\runs\n6d_highpower_b10") @Rest
} elseif ($Command -eq "n6d-monitor") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6c_monitor.py") --run (Join-Path $PSScriptRoot "..\runs\n6d_highpower_b10") @Rest
} elseif ($Command -eq "n6e") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6b_diffusion_eval.py") --config (Join-Path $PSScriptRoot "..\configs\n6e_highpower.json") --run (Join-Path $PSScriptRoot "..\runs\n6e_highpower_b11") @Rest
} elseif ($Command -eq "n6e-monitor") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6c_monitor.py") --run (Join-Path $PSScriptRoot "..\runs\n6e_highpower_b11") @Rest
} elseif ($Command -eq "n6f") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6f_train_eval.py") --config (Join-Path $PSScriptRoot "..\configs\n6f_d4000.json") --run (Join-Path $PSScriptRoot "..\runs\n6f_d4000_b10") @Rest
} elseif ($Command -eq "n6f-monitor") {
  & $PythonExe -B (Join-Path $PSScriptRoot "n6c_monitor.py") --run (Join-Path $PSScriptRoot "..\runs\n6f_d4000_b10") @Rest
} elseif ($Command -eq "test") {
  & $PythonExe -B -m unittest discover -s tests -v @Rest
} elseif ($Command -eq "g05-cache") {
  # G05-C teacher-target cache. Launched through this script so the runtime
  # contract (12 cache roots inside the project, offline loading, -B, cwd) is the
  # one the rest of the project already uses.
  & $PythonExe -B (Join-Path $PSScriptRoot "..\research\deployment_efficiency\g05_teacher_cache.py") @Rest
} elseif ($Command -eq "g05-train") {
  & $PythonExe -B (Join-Path $PSScriptRoot "..\research\deployment_efficiency\g05_train.py") @Rest
} elseif ($Command -eq "g05-accept") {
  & $PythonExe -B (Join-Path $PSScriptRoot "..\research\deployment_efficiency\g05_accept.py") @Rest
} else {
  & $PythonExe -B -m spatial $Command @Rest
}
exit $LASTEXITCODE



