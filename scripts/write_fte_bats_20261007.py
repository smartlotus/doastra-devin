# -*- coding: ascii -*-
"""One-shot generator for the 2026-10-07 FTE stage BAT launchers.

Writes ASCII + CRLF bytes only (cmd.exe reads batch files by byte offset;
tests/test_bat_launchers.py enforces exactly this for generated wrappers).
"""
from pathlib import Path

BATS = {
'Launch_FTE_A_DeploymentFit.bat': r'''@echo off
title DOASTRA FTE A: deployment-fit diagnosis (no retraining)
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Plan 2026-10-07 step A (cap 1 GPU h): same-weight, same-window deployment
rem error for the frozen old BC and the R-BC step5000 checkpoint - deploy eval
rem vs BN batch-stat vs recalibrated BN, with hook proof and train/serve
rem consistency. No training, no collection.
set /p FIT_NOTE=Authorization note (who authorized this diagnosis): 
if "%FIT_NOTE%"=="" set FIT_NOTE=user-authorized-deployment-fit-20261007
"%PYTHON%" -u -B -m research.skill_recovery.deployment_fit --run "runs\deployment_fit_20261007" --cap-hours 1 --user-note "%FIT_NOTE%"
echo.
echo Diagnosis finished. Output: runs\deployment_fit_20261007\DEPLOYMENT_FIT_DIAGNOSIS.md
pause
''',

'Launch_FTE_B1_FeatureCache.bat': r'''@echo off
title DOASTRA FTE B1: teacher conditioning feature cache (frozen encoder)
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Plan 2026-10-07 step B (cache part): z_T for every replan-boundary window
rem of the 28 teacher episodes (24 train / 4 diagnostic validation), resumable
rem per episode. Extraction time is recorded separately from training time.
set /p FTE_NOTE=Authorization note (who authorized this cache): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-cache-20261007
"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge split --run "runs\fte_bridge_20261007"
"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge cache-features --run "runs\fte_bridge_20261007" --cap-hours 1 --user-note "%FTE_NOTE%"
echo.
echo Feature cache finished. Output: runs\fte_bridge_20261007\FEATURES_MANIFEST.json
pause
''',

'Launch_FTE_B2_TrainPilot.bat': r'''@echo off
title DOASTRA FTE B2: six-step action head pilot (fixed 64 windows)
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Plan 2026-10-07 step B (pilot): head training on the fixed 64-window
rem subset, at most 1000 updates, constant lr 3e-4, batch 16, against a
rem constant-action baseline. Working thresholds: coord MAE about 2 mm, L2 p95
rem about 5 mm (underfitting screen, not a success guarantee).
set /p FTE_NOTE=Authorization note (who authorized this pilot): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-pilot-20261007
"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge train --run "runs\fte_bridge_20261007" --stage pilot --cap-hours 1 --user-note "%FTE_NOTE%"
echo.
echo Pilot finished. Output: runs\fte_bridge_20261007\RESULT_FTE_PILOT.json
pause
''',

'Launch_FTE_B3_TrainFull.bat': r'''@echo off
title DOASTRA FTE B3: six-step action head full training (24 train episodes)
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Plan 2026-10-07 step B (full): only after the pilot fit screen. All
rem qualifying replan-boundary windows of the 24 train episodes, at most
rem 3000 updates, batch 64, same configuration, fixed endpoint.
set /p FTE_NOTE=Authorization note (who authorized this training): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-full-20261007
"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge train --run "runs\fte_bridge_20261007" --stage full --cap-hours 1 --user-note "%FTE_NOTE%"
echo.
echo Full training finished. Output: runs\fte_bridge_20261007\RESULT_FTE_FULL.json
pause
''',

'Launch_FTE_C1_Replay.bat': r'''@echo off
title DOASTRA FTE C1: replay recorded actions from 4 training initial states
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Plan 2026-10-07 step C (replay first): the recorded executed actions of
rem 4 train episodes must still complete the task in the current environment.
rem A replay failure is a material/executability finding, NOT a student
rem failure - the chain refuses to blame the student for it.
set /p FTE_NOTE=Authorization note (who authorized this replay): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-replay-20261007
"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge replay --run "runs\fte_bridge_20261007" --cap-hours 0.5 --user-note "%FTE_NOTE%"
echo.
echo Replay finished. Output: runs\fte_bridge_20261007\REPLAY_TRAIN_INITIAL_STATES.json
pause
''',

'Launch_FTE_C2_ClosedLoopTrain.bat': r'''@echo off
title DOASTRA FTE C2: FTE-6 closed loop from the training initial states
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Plan 2026-10-07 step C (closed loop): FTE-6 runs from the same 4 training
rem initial states, full low-dim trajectories + contact recorded. Only after
rem a sane replay; the 20 dev resets come later (C3), never before.
set /p FTE_NOTE=Authorization note (who authorized this closed loop): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-closed-loop-20261007
"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge closed-loop-train --run "runs\fte_bridge_20261007" --cap-hours 0.5 --user-note "%FTE_NOTE%"
echo.
echo Closed loop finished. Output: runs\fte_bridge_20261007\FTE_CLOSED_LOOP_TRAIN_INITIAL_STATES.json
pause
''',

'Launch_FTE_C3_DevEval.bat': r'''@echo off
title DOASTRA FTE C3: paired dev eval, FTE-6 vs old BC on 20 home resets
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Plan 2026-10-07 step C (dev resets): 20 home development resets (window
rem base 20261301, disjoint from the registered evaluation base 20261201).
rem FTE-6 and the frozen old BC run on the SAME resets; pairing is by
rem condition+seed. Add the R-BC student when prompted if wanted.
set /p FTE_NOTE=Authorization note (who authorized this dev eval): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-dev-eval-20261007
set /p FTE_RBC=Include R-BC as a third model? (y/N): 
if /I "%FTE_RBC%"=="y" (
    "%PYTHON%" -u -B -m research.skill_recovery.rollout dev-eval --fte6-run "runs\fte_bridge_20261007" --rbc-run "runs\rbc_spatial_seed5101_dc1b878fffb6" --resets 20 --condition home --mode h6 --run "runs\fte_bridge_20261007_dev" --cap-hours 1 --user-note "%FTE_NOTE%"
) else (
    "%PYTHON%" -u -B -m research.skill_recovery.rollout dev-eval --fte6-run "runs\fte_bridge_20261007" --resets 20 --condition home --mode h6 --run "runs\fte_bridge_20261007_dev" --cap-hours 1 --user-note "%FTE_NOTE%"
)
echo.
echo Dev eval finished. Output: runs\fte_bridge_20261007_dev\DEV_CLOSED_LOOP.json
pause
''',

'Launch_FTE_D_Relabel.bat': r'''@echo off
title DOASTRA FTE D: in-situ student-state relabel (conditional branch)
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Plan 2026-10-07 step D (ONLY when C shows "able but drifting"): online
rem in-situ teacher queries at replan moments, 12 episodes x at most 8
rem queries, 96 total, spread over contact phases by quota. finite output is
rem label_valid only - recovery is measured later by behaviour.
set /p FTE_NOTE=Authorization note (who authorized this collection): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-relabel-20261007
set /p FTE_STU=Student to correct (rbc / fte6 / old_bc, blank = fte6): 
if "%FTE_STU%"=="" set FTE_STU=fte6
"%PYTHON%" -u -B -m research.skill_recovery.relabel collect --student %FTE_STU% --fte6-run "runs\fte_bridge_20261007" --rbc-run "runs\rbc_spatial_seed5101_dc1b878fffb6" --run "runs\rbc_relabel_20261007" --cap-hours 4 --user-note "%FTE_NOTE%"
echo.
echo Relabel collection finished. Output: runs\rbc_relabel_20261007\RELABEL_RECEIPT.json
pause
''',

'Launch_FTE_Chain.bat': r'''@echo off
title DOASTRA FTE chain: A to C auto-linked (plan 2026-10-07)
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Auto-linking of the authorized cycle: deployment fit -> split -> feature
rem cache -> pilot [G1 fit screen] -> full training -> replay [G2
rem executability] -> closed loop [G3 train-state ability] -> 20-reset dev
rem eval. Each stage keeps its own run dir, budget cap and STOP handling;
rem the gates apply the plan's written decision rules and stop the chain on
rem the registered branches. Re-clicking resumes from the stage receipts.
set /p CHAIN_NOTE=Authorization note (who authorized this chain): 
if "%CHAIN_NOTE%"=="" set CHAIN_NOTE=user-authorized-fte-chain-20261007
"%PYTHON%" -u -B -m research.skill_recovery.fte_chain run --user-note "%CHAIN_NOTE%"
echo.
echo Chain state: runs\fte_chain_20261007\CHAIN_STATE.json
pause
''',

'Monitor_FTE.bat': r'''@echo off
title DOASTRA FTE MONITOR (read-only)
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
rem Read-only view of the 2026-10-07 stages (deployment fit, FTE bridge,
rem chain, relabel v2). Closing this window never stops a run. Q closes only
rem the monitor. To pause a stage, place STOP in that run directory via
rem Stop_FTE.bat.
"C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe" -u scripts\rbc_monitor.py
pause
''',

'Stop_FTE.bat': r'''@echo off
title DOASTRA FTE: request pause (scoped, one stage at a time)
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Pausing is ALWAYS a file request in that stage's own run directory - this
rem never kills a process and never touches a sibling stage. The worker
rem finishes its current unit at the safe boundary, writes PAUSE_REQUEST.json
rem and exits. Resume with the matching Resume_FTE_*.BAT (that entry is the
rem only thing allowed to consume the STOP marker, and it archives it).
echo Which stage do you want to pause?
echo   1) chain only (stops further auto-linking; running stage keeps going)
echo   2) A  deployment-fit diagnosis      runs\deployment_fit_20261007
echo   3) B1/C1/C2 bridge stages           runs\fte_bridge_20261007
echo   4) C3 dev eval                      runs\fte_bridge_20261007_dev
echo   5) D  student-state relabel         runs\rbc_relabel_20261007
echo   6) EVERY FTE stage (chain + all dirs) - whole-cycle stop
set /p SCOPE=Choice [1-6]: 
if "%SCOPE%"=="1" set STAGE=chain
if "%SCOPE%"=="2" set STAGE=deployment_fit
if "%SCOPE%"=="3" set STAGE=train_pilot
if "%SCOPE%"=="4" set STAGE=dev_eval
if "%SCOPE%"=="5" set STAGE=relabel
if not defined SCOPE (
    echo No choice given - nothing was written.
    pause
    goto :eof
)
set /p PAUSE_NOTE=Reason / who requested the pause: 
if "%PAUSE_NOTE%"=="" set PAUSE_NOTE=operator-pause-request
if "%SCOPE%"=="6" (
    "%PYTHON%" -u -B -m research.skill_recovery.cycle_control pause --all-fte --note "%PAUSE_NOTE%"
    if errorlevel 1 goto :failed
    goto :shown
)
if not defined STAGE (
    echo Choice "%SCOPE%" is not one of 1-6 - nothing was written.
    goto :failed
)
"%PYTHON%" -u -B -m research.skill_recovery.cycle_control pause --stage %STAGE% --note "%PAUSE_NOTE%"
if errorlevel 1 goto :failed
:shown
echo.
echo The worker pauses at its next safe boundary - watch Monitor_FTE.bat.
echo Resume later with the matching Resume_FTE_*.BAT; already-submitted work
echo is never re-run and the budget ledger keeps counting up.
pause
goto :eof
:failed
echo.
echo Pause request FAILED - no marker was written by this window.
pause
''',

'Launch_FTE_C4_Perturb.bat': r'''@echo off
title DOASTRA FTE C4: action-accuracy sensitivity (4 states x 4 levels)
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Plan 2026-10-07 sec. 5.C conditional branch: replay the recorded successful
rem actions with seeded fixed noise at 0/2/5/10 mm on the SAME 4 training
rem initial states, capped at 16 cells. Injected noise is NOT the student
rem error; this only quantifies how sharply contact and success respond.
set /p FTE_NOTE=Authorization note (who authorized this sensitivity grid): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-perturb-20261007
"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge perturb --run "runs\fte_bridge_20261007" --episodes 4 --cap-hours 0.5 --user-note "%FTE_NOTE%"
echo.
echo Output: runs\fte_bridge_20261007\FTE_ACTION_PERTURBATION.json
pause
''',

'Launch_FTE_C5_BridgeCost.bat': r'''@echo off
title DOASTRA FTE C5: measured resident cost of the bridge (plan 4.3)
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Counts every resident parameter block by module name, then times chunk
rem latency over cached real windows. If the teacher denoiser blocks are still
rem resident the report marks the lightweight claim NOT supported: it measures
rem instead of assuming (plan sec. 4.3 forbids an idle denoiser in a cost figure).
set /p FTE_NOTE=Authorization note (who authorized this measurement): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-cost-20261007
"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge cost --run "runs\fte_bridge_20261007" --windows 48 --cap-hours 0.25 --user-note "%FTE_NOTE%"
echo.
echo Output: runs\fte_bridge_20261007\FTE_BRIDGE_COST.json
pause
''',

'Launch_FTE_E1_TruthState.bat': r'''@echo off
title DOASTRA FTE E1: privileged truth-state learnability ceiling
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem Run this only after the chain stopped with STOPPED_E1_UNDERFIT. It feeds
rem simulator ground truth (object offset, yaw error, joints) to a small head
rem and asks whether the SAME executed six-step targets are learnable at all.
rem A success here is an UPPER BOUND diagnostic, never a student or vision
rem result - the report carries privileged_input=true and deployment_claim=
rem false. Stage 1 collects, stage 2 fits on CPU, both honour STOP.
set /p FTE_NOTE=Authorization note (who authorized this E1 diagnostic): 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-e1-20261007
"%PYTHON%" -u -B -m research.skill_recovery.truth_state_diagnostic collect --run "runs\fte_bridge_20261007" --episodes 4 --cap-hours 0.25 --user-note "%FTE_NOTE%"
if errorlevel 1 goto :failed
"%PYTHON%" -u -B -m research.skill_recovery.truth_state_diagnostic fit --run "runs\fte_bridge_20261007" --updates 1000 --device cpu
echo.
echo Output: runs\fte_bridge_20261007\TRUTH_STATE_DIAGNOSTIC.json
pause
goto :eof
:failed
echo Collect failed - the fit stage was not run.
pause
''',

'Status_FTE.bat': r'''@echo off
title DOASTRA FTE: pause / resume state of every stage (read-only)
cd /d "%~dp0"
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
rem One-shot readable state: NOT_STARTED / PAUSE_REQUESTED (operator asked, the
rem worker has not reached its boundary yet) / PAUSED (it stopped and saved) /
rem RUNNING / BUDGET_EXHAUSTED / COMPLETE, plus the cumulative budget seconds.
rem Nothing here writes anything.
"%PYTHON%" -u -B -m research.skill_recovery.cycle_control status
echo.
echo For one stage in detail: python -m research.skill_recovery.cycle_control status --stage chain
pause
''',
}


# Resume entries. Each one consumes the pause marker of its own run directory
# (archiving it under pause_history/) and only then re-dispatches the same
# stage command the Launch BAT uses. Without that consume step the dispatch
# dies in check_authorization with "STOP present in the run directory".
COMMON_RESUME_HEAD = r'''@echo off
title DOASTRA FTE RESUME: @TITLE@
cd /d "%~dp0"
call setenv_rbc.bat
set PYTHONUTF8=1
set PYTHONDONTWRITEBYTECODE=1
set PYTHON=C:\Users\28389\Desktop\lerobot\so101-workspace\envs\so101\python.exe
@COMMENT@set /p FTE_NOTE=Who authorizes this resume of the SAME run: 
if "%FTE_NOTE%"=="" set FTE_NOTE=user-authorized-fte-resume-20261007
rem Step 1: only an explicit resume entry may consume the pause marker. It
rem refuses a live owner and refuses a run that was never paused, so this can
rem never start a fresh run in disguise. The marker bytes are archived.
"%PYTHON%" -u -B -m research.skill_recovery.cycle_control resume --stage @STAGE@ --note "%FTE_NOTE%"
if errorlevel 1 goto :failed
rem Step 2: dispatch the same stage, same run directory, same budget cap.
rem Completed units are skipped from receipts; the current unit resumes.
'''

RESUME_BATS = {
'Resume_FTE_Chain.bat': dict(
    stage='chain', title='chain A to C auto-link',
    comment='rem Resumes the chain AND the bridge stage it is sitting on - a '
            'chain resume that left the stage marked STOP would just pause '
            'again immediately.\n',
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.fte_chain run '
              r'--user-note "resume: %FTE_NOTE%"'],
    finish=r'echo Chain state: runs\fte_chain_20261007\CHAIN_STATE.json'),

'Resume_FTE_A_DeploymentFit.bat': dict(
    stage='deployment_fit', title='A deployment-fit diagnosis',
    comment=None,
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.deployment_fit '
              r'--run "runs\deployment_fit_20261007" --cap-hours 1 '
              r'--user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\deployment_fit_20261007\DEPLOYMENT_FIT_DIAGNOSIS.md'),

'Resume_FTE_B1_FeatureCache.bat': dict(
    stage='cache_features', title='B1 teacher feature cache',
    comment='rem Resumable per episode: episodes whose cache file verifies are '
            'skipped, not re-extracted. split is rerun first because it is '
            'deterministic and cheap, and a resume must be able to continue a '
            'run that stopped before the split was written.\n',
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge '
              r'split --run "runs\fte_bridge_20261007"',
              r'"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge '
              r'cache-features --run "runs\fte_bridge_20261007" --cap-hours 1 '
              r'--user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\fte_bridge_20261007\FEATURES_MANIFEST.json'),

'Resume_FTE_B2_TrainPilot.bat': dict(
    stage='train_pilot', title='B2 action-head pilot (fixed 64 windows)',
    comment='rem The head checkpoint carries optimizer, step counter and RNG '
            'state, so the update timeline continues where it stopped.\n',
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge '
              r'train --run "runs\fte_bridge_20261007" --stage pilot '
              r'--cap-hours 1 --user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\fte_bridge_20261007\RESULT_FTE_PILOT.json'),

'Resume_FTE_B3_TrainFull.bat': dict(
    stage='train_full', title='B3 full 24-episode training',
    comment=None,
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge '
              r'train --run "runs\fte_bridge_20261007" --stage full '
              r'--cap-hours 1 --user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\fte_bridge_20261007\RESULT_FTE_FULL.json'),

'Resume_FTE_C1_Replay.bat': dict(
    stage='replay', title='C1 recorded-action replay from training states',
    comment=None,
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge '
              r'replay --run "runs\fte_bridge_20261007" --cap-hours 0.5 '
              r'--user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\fte_bridge_20261007\REPLAY_TRAIN_INITIAL_STATES.json'),

'Resume_FTE_C2_ClosedLoopTrain.bat': dict(
    stage='closed_loop_train', title='C2 closed loop from training states',
    comment=None,
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge '
              r'closed-loop-train --run "runs\fte_bridge_20261007" '
              r'--cap-hours 0.5 --user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\fte_bridge_20261007\FTE_CLOSED_LOOP_TRAIN_INITIAL_STATES.json'),

'Resume_FTE_C3_DevEval.bat': dict(
    stage='dev_eval', title='C3 20-reset paired dev eval',
    comment='rem Only the episodes whose receipts are missing are re-run, so a '
            'resume does not repeat finished resets.\n',
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.rollout dev-eval '
              r'--fte6-run "runs\fte_bridge_20261007" --resets 20 '
              r'--condition home --mode h6 --run "runs\fte_bridge_20261007_dev" '
              r'--cap-hours 1 --user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\fte_bridge_20261007_dev\DEV_CLOSED_LOOP.json'),

'Resume_FTE_C4_Perturb.bat': dict(
    stage='perturbation', title='C4 action-accuracy sensitivity grid',
    comment='rem Resumable per (episode, level) cell: measured cells are read '
            'back from FTE_ACTION_PERTURBATION.json and never re-run.\n',
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge '
              r'perturb --run "runs\fte_bridge_20261007" --episodes 4 '
              r'--cap-hours 0.5 --user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\fte_bridge_20261007\FTE_ACTION_PERTURBATION.json'),

'Resume_FTE_C5_BridgeCost.bat': dict(
    stage='bridge_cost', title='C5 measured resident cost of the bridge',
    comment=None,
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.teacher_feature_bridge '
              r'cost --run "runs\fte_bridge_20261007" --windows 48 '
              r'--cap-hours 0.25 --user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\fte_bridge_20261007\FTE_BRIDGE_COST.json'),

'Resume_FTE_E1_TruthState.bat': dict(
    stage='truth_state', title='E1 privileged truth-state ceiling',
    comment='rem Resumes BOTH halves of the diagnostic: collect skips episodes '
            'already in TRUTH_STATE_MANIFEST.json, fit re-reads the cache.\n',
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.truth_state_diagnostic '
              r'collect --run "runs\fte_bridge_20261007" --episodes 4 '
              r'--cap-hours 0.25 --user-note "%FTE_NOTE%"',
              r'"%PYTHON%" -u -B -m research.skill_recovery.truth_state_diagnostic '
              r'fit --run "runs\fte_bridge_20261007" --updates 1000 '
              r'--device cpu'],
    finish=r'echo Output: runs\fte_bridge_20261007\TRUTH_STATE_DIAGNOSTIC.json'),

'Resume_FTE_D_Relabel.bat': dict(
    stage='relabel', title='D student-state relabel queries',
    comment=None,
    dispatch=[r'"%PYTHON%" -u -B -m research.skill_recovery.relabel collect '
              r'--run "runs\rbc_relabel_20261007" --cap-hours 4 '
              r'--user-note "%FTE_NOTE%"'],
    finish=r'echo Output: runs\rbc_relabel_20261007\RELABEL_RECEIPT.json'),
}

FAILED_TAIL = r'''
goto :eof
:failed
echo.
echo Resume REFUSED - the stage was not dispatched and nothing was cleared.
echo Read the message above; the run directory and its receipts are untouched.
pause
'''


def build_resume_bat(spec):
    body = (COMMON_RESUME_HEAD
            .replace('@TITLE@', spec['title'])
            .replace('@COMMENT@', spec['comment'] or '')
            .replace('@STAGE@', spec['stage']))
    tail = '\n'.join(spec['dispatch']) + '\n\necho.\n' + spec['finish'] + '\n'
    return body + tail + FAILED_TAIL


def main():
    produced = dict(BATS)
    for name, spec in RESUME_BATS.items():
        produced[name] = build_resume_bat(spec)
    for name, body in produced.items():
        # Long workers survive closing the launch window. Control/status and
        # the short deterministic split stay synchronous.
        if name.startswith(('Launch_FTE_', 'Resume_FTE_')):
            lines = body.splitlines()
            for index, line in enumerate(lines):
                if '-m research.skill_recovery.' not in line:
                    continue
                if 'cycle_control ' in line or 'teacher_feature_bridge split ' in line:
                    continue
                # E1 is a two-command conditional diagnostic: keep its
                # collection and CPU fit sequential in the wrapper.
                if 'truth_state_diagnostic' in line:
                    continue
                if 'rollout dev-eval' in line:
                    line += ' --include-teacher'
                lines[index] = line + ' --detach'
            body = '\n'.join(lines) + '\n'
            if name.startswith('Resume_FTE_'):
                body = body.replace('\ngoto :eof\n:failed', '\npause\ngoto :eof\n:failed')
        data = body.replace('\n', '\r\n').encode('ascii')
        assert data.startswith(b'@echo off\r\n'), name
        assert b'\n' not in data.replace(b'\r\n', b''), name
        assert b'@TITLE@' not in data and b'@STAGE@' not in data \
            and b'@COMMENT@' not in data, name
        Path(name).write_bytes(data)
        print(f'wrote {name} ({len(data)} bytes)')
    return produced


if __name__ == '__main__':
    main()
