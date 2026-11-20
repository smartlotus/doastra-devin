"""Write the campaign launcher/monitor .bat wrappers as CRLF, pure-ASCII batch files.

cmd.exe tracks batch files by byte offset. A file that mixes bare LF line endings with multi-byte
characters makes it resume in the middle of a line and execute comment fragments as commands,
which is how these launchers failed silently. Keeping the body ASCII and the endings CRLF removes
that class of failure, and tests/test_bat_launchers.py keeps it that way. Filenames stay Chinese
because that is what the user double-clicks.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# The one interpreter on this box that can import lerobot. The chain launches stages with it as
# well, so a double-clicked wrapper and a chained start cannot disagree about what runs the code.
INTERPRETER = 'C:\\Users\\28389\\Desktop\\lerobot\\so101-workspace\\envs\\so101\\python.exe'
PY = '"' + INTERPRETER + '"'

COMMON = """@echo off
cd /d "%~dp0"
set PYTHONDONTWRITEBYTECODE=1
set PYTHONNOUSERSITE=1
set PYTHONUTF8=1
set PYTHONPATH=%~dp0src
"""
ISOLATION = """set HF_HUB_OFFLINE=1
set HF_DATASETS_OFFLINE=1
set CUBLAS_WORKSPACE_CONFIG=:4096:8
set HF_HOME=%~dp0.runtime\\cache\\hf
set HF_HUB_CACHE=%~dp0.runtime\\cache\\hf\\hub
set HF_DATASETS_CACHE=%~dp0.runtime\\cache\\datasets
set TORCH_HOME=%~dp0.runtime\\cache\\torch
set TORCH_EXTENSIONS_DIR=%~dp0.runtime\\torch_extensions
set MPLCONFIGDIR=%~dp0.runtime\\matplotlib
set XDG_CACHE_HOME=%~dp0.runtime\\cache
set TEMP=%~dp0.runtime\\tmp
set TMP=%~dp0.runtime\\tmp
set TMPDIR=%~dp0.runtime\\tmp
set CUDA_CACHE_PATH=%~dp0.runtime\\cuda
set NUMBA_CACHE_DIR=%~dp0.runtime\\numba
if not exist "%HF_HOME%" mkdir "%HF_HOME%"
if not exist "%TEMP%" mkdir "%TEMP%"
"""
NOTE = """rem Body is pure ASCII with CRLF endings on purpose: cmd.exe tracks batch files by byte offset,
rem so bare LF plus multi-byte characters makes it resume mid-line and run comment fragments as
rem commands. That silent failure is what broke these launchers before.
rem --start-detached validates the config, creates <run>/logs BEFORE redirecting, spawns the
rem coordinator with no console at all, then reports RUNNING or NOT RUNNING with the log tail.
"""
VERDICT = """if errorlevel 1 (
  echo.
  echo LAUNCH FAILED - nothing was started. The lines above say why.
) else (
  echo.
  echo LAUNCH OK - detached coordinator, no console window to close.
  echo Snapshot any time with the matching monitor batch file, or run.ps1 n6X-monitor --snapshot.
)
pause
"""


def launch(title, script, args, log_name, config=None):
    """A launcher that cannot fail silently.

    Every attempt first runs the runner's own --preflight, shows it, and keeps it in a log file
    beside the project, because a window that closes in half a second used to erase the diagnosis -
    two separate launch failures on this project were only visible later, from the receipts. A
    failing preflight stops before anything can start, so a rejected config can never leave a
    half-created run behind.
    """
    check = ''
    if config:
        check = ('if not exist "%~dp0' + config + '" (\r\n'
                 '  echo MISSING CONFIG - ' + config + ' is not beside this folder.\r\n'
                 '  pause\r\n'
                 '  exit /b 2\r\n'
                 ')\r\n').replace('\r\n', '\n')
    head = ('echo ============================================================\r\n'
            'echo ' + title + '\r\n'
            'echo project  : %~dp0.\r\n'
            'echo command  : scripts\\' + script + '\r\n'
            'echo attempt log: .runtime\\' + log_name + '\r\n'
            'echo ============================================================\r\n'
            'if not exist "%~dp0.runtime" mkdir "%~dp0.runtime"\r\n').replace('\r\n', '\n')
    pre = (PY + ' -u -B scripts\\' + script + ' --preflight ' + args +
           ' > ".runtime\\' + log_name + '" 2>&1\n'
           + 'type ".runtime\\' + log_name + '"\n'
           + 'if errorlevel 1 (\n'
           '  echo.\n'
           '  echo PREFLIGHT FAILED - nothing was started. The text above is also in the attempt log.\n'
           '  pause\n'
           '  exit /b 1\n'
           ')\n')
    go = (PY + ' -u -B scripts\\' + script + ' --start-detached ' + args +
          ' >> ".runtime\\' + log_name + '" 2>&1\n'
          + 'type ".runtime\\' + log_name + '"\n')
    return (COMMON + ISOLATION + 'title ' + title + '\n' + NOTE + head + check + pre + go
            + VERDICT)
MONITOR_END = """echo.
echo Monitor window closed. The coordinator is unaffected.
echo Any crash text: .runtime\\{err}
pause
"""


def analyse(title, script, args):
    """Analysis wrappers run in the window they are opened from: CPU-only, no lock, no detach."""
    return (COMMON + 'title ' + title + '\n'
            + 'rem Read-only over runs/. The published package lands under reports/, and an existing\n'
            + 'rem package is never overwritten, so a rerun needs an explicit --out directory.\n'
            + PY + ' -B scripts\\' + script + ' ' + args + '\n'
            + 'if errorlevel 1 (\n'
            + '  echo.\n'
            + '  echo ANALYSIS FAILED - nothing was published. Read the message above.\n'
            + ') else (\n'
            + '  echo.\n'
            + '  echo ANALYSIS OK - the printed paths are the deliverables.\n'
            + ')\n'
            + 'pause\n')


def watch(title, args, err):
    return (COMMON + 'title ' + title + '\n'
            + PY + ' -B scripts\\n6c_monitor.py ' + args + ' 2> ".runtime\\' + err + '"\n'
            + MONITOR_END.format(err=err))


CHAIN = """title DOASTRA STAGE CHAIN N6D -> N6E -> N6F -> N7
rem Each hand-off waits for the previous stage to report COMPLETE with every registered node PASS
rem at its full cell, and refuses on a pause, a failure, a short cell, a stale heartbeat or a busy
rem GPU. A transient refusal (GPU still draining, lock released a second later) is retried for up
rem to eight attempts, so a hand-off does not die on a one-second race. Stages that may be started
rem must be named in --confirm, so this cannot fire by accident.
""" + PY + """ -B scripts\\n6_chain.py --detach --sequence n6d,n6e,n6f,n7 --confirm n6e,n6f,n7
if errorlevel 1 (
  echo HAND-OFF NOT ARMED - read the message above.
) else (
  echo HAND-OFF ARMED - the chain waits for each stage, then starts the next on its own verdict.
  echo Chain log: .runtime\\n6_chain_<stamp>.log and the decision receipt .runtime\\n6_chain.log
)
pause
"""


def chain_bat():
    return COMMON + CHAIN


N7_CHAIN = """title DOASTRA STAGE CHAIN N6F -> N7
rem Armed while N6F is still running: the first stage of the sequence can never be started or
rem restarted by this driver, so it only waits for N6F to close cleanly and then launches N7.
rem A pause, a failure, a short cell or a stale heartbeat stops the chain instead of continuing.
""" + PY + """ -B scripts\\n6_chain.py --detach --sequence n6f,n7 --confirm n7
if errorlevel 1 (
  echo HAND-OFF NOT ARMED - read the message above.
) else (
  echo HAND-OFF ARMED for N7 after N6F. Receipt: .runtime\\n6_chain.log
)
pause
"""


def n7_chain_bat():
    return COMMON + N7_CHAIN


N8_CHAIN = """title DOASTRA STAGE CHAIN N7 -> N8A -> N8B1000 -> N8B4000
rem N7 is already COMPLETE, so the first stage of this sequence only has to be read: a completed,
rem fully PASSed stage returns 'done' and is never restarted. The three N8 stages then run back to
rem back in the order that makes them interpretable -- schedule isolation first, then both training
rem lengths of the four new optimizer seeds, which are paired seed by seed.
rem Each hand-off refuses on a pause, a failure, a short cell, a stale heartbeat or a busy GPU.
rem --confirm must name every stage this driver may start, so this cannot fire by accident.
""" + PY + """ -B scripts\\n6_chain.py --detach --sequence n7,n8a,n8b1000,n8b4000 --confirm n8a,n8b1000,n8b4000
if errorlevel 1 (
  echo HAND-OFF NOT ARMED - read the message above.
) else (
  echo HAND-OFF ARMED for N8A, N8B1000 and N8B4000 after N7. Receipt: .runtime\\n6_chain.log
)
pause
"""


def n8_chain_bat():
    return COMMON + N8_CHAIN


def stage_launcher(key, title, script, run, config):
    """One launch wrapper per registered stage, with the run path spelled out.

    The path is always explicit even where the runner has a matching default: the N6F default run
    directory is the 4000-update cell, so a wrapper that relied on defaults could point a new config
    at a committed run and be refused only after the click.
    """
    return launch(title, script, f'--config configs\\{config} --run runs\\{run}',
                  f'launch_{key}.log', f'configs\\{config}')


def stage_monitor(run, name):
    return watch(f'DOASTRA {name} MONITOR', f'--run runs\\{run}', f'{name.lower()}_monitor_err.txt')


# One pause wrapper per stage the chain may start. The mapping is written here rather than imported
# from n6_chain.STAGES because n6_chain imports this module before it defines STAGES; the two are
# held in agreement by tests/test_bat_launchers.py instead. Until this existed the only pause file
# on disk was 暂停N6C.bat, and the monitor's footer printed 暂停N6D.bat - a file nobody has.
PAUSE_STAGES = {
    'n6d': ('n6c_batched_eval.py', 'n6d_highpower_b10'),
    'n6e': ('n6b_diffusion_eval.py', 'n6e_highpower_b11'),
    'n6f': ('n6f_train_eval.py', 'n6f_d4000_b10'),
    'n7': ('n6b_diffusion_eval.py', 'n7_act_paired'),
    'n8a': ('n6f_train_eval.py', 'n8a_schedule_isolated_b10'),
    'n8b1000': ('n6f_train_eval.py', 'n8b_replicate_1000u_b10'),
    'n8b4000': ('n6f_train_eval.py', 'n8b_replicate_4000u_b10'),
    'n9': ('n9_spatial_eval.py', 'n9_spatial_response'),
}


def pause_launcher(key, script, run):
    """Ask the stage that is running to stop at its next work unit, through the runner that owns it.

    The STOP marker is project-wide, so any runner can raise it; going through the stage's own
    runner keeps the reason line and the recorded run path honest. Nothing is signalled: training
    reads the marker at an optimizer boundary (and saves a checkpoint first), evaluation reads it
    after the batch in flight. Bodies stay ASCII because cmd.exe reads batch files by byte offset.
    """
    label = key.upper()
    return (COMMON + 'title DOASTRA ' + label + ' PAUSE\n'
            + 'rem One shared STOP marker for the whole project. The stage that is running honours\n'
            + 'rem it at its next work unit: training at an optimizer boundary after saving a\n'
            + 'rem checkpoint, evaluation after the batch in flight. No process is signalled.\n'
            + 'rem Resume with the same stage launcher; it skips committed nodes and continues from\n'
            + 'rem the newest checkpoint.\n'
            + PY + ' -B scripts\\' + script + ' --pause --run runs\\' + run + '\n'
            + 'echo Pause requested. The stage stays PAUSED until it is started again.\n'
            + 'pause\n')


# The N8 closure package. Four PF-2 contrasts share one package but never one directory: each pins
# its registered contrast name, which selects both the destination and the cells it may analyse.
PF2_CLOSURE_PACKAGE = 'reports\\post_n8_closure_20260921'
PF2_CONTRAST_ARGS = {
    'schedule_S_minus_D': '--baseline runs\\n6d_highpower_b10 --followup runs\\n8a_schedule_isolated_b10 '
                          '--baseline-updates 1000 --followup-updates 1000 --seeds 4201,4202',
    'duration_F_minus_S': '--baseline runs\\n8a_schedule_isolated_b10 --followup runs\\n6f_d4000_b10 '
                          '--baseline-updates 1000 --followup-updates 4000 --seeds 4201,4202',
    'combined_reference': '--baseline runs\\n6d_highpower_b10 --followup runs\\n6f_d4000_b10 '
                          '--baseline-updates 1000 --followup-updates 4000 --seeds 4201,4202',
    'new4_within_seed_recipe': '--baseline runs\\n8b_replicate_1000u_b10 --followup runs\\n8b_replicate_4000u_b10 '
                               '--baseline-updates 1000 --followup-updates 4000 --seeds 4301,4302,4303,4304',
}
PF2_CONTRAST_TITLES = {
    'schedule_S_minus_D': ('分析PF2对比S减D.bat', 'DOASTRA PF-2 SCHEDULE S MINUS D'),
    'duration_F_minus_S': ('分析PF2对比F减S.bat', 'DOASTRA PF-2 DURATION F MINUS S'),
    'combined_reference': ('分析PF2参考F减D.bat', 'DOASTRA PF-2 REFERENCE F MINUS D'),
    'new4_within_seed_recipe': ('分析PF2对比新四种子配方.bat', 'DOASTRA PF-2 NEW4 WITHIN-SEED RECIPE'),
}


def pf2_contrast_bat(name):
    file_name, title = PF2_CONTRAST_TITLES[name]
    return file_name, analyse(title, 'pf2_paired.py',
                              f'--contrast {name} {PF2_CONTRAST_ARGS[name]} '
                              f'--package {PF2_CLOSURE_PACKAGE}')


FILES = {
    '发车N6C.bat': launch('DOASTRA N6C LAUNCH', 'n6c_batched_eval.py', '', 'launch_n6c.log'),
    '发车N6D.bat': launch('DOASTRA N6D LAUNCH', 'n6c_batched_eval.py',
                          '--config configs\\n6d_highpower.json '
                          '--run runs\\n6d_highpower_b10',
                          'launch_n6d.log', 'configs\\n6d_highpower.json'),
    '发车N6E.bat': launch('DOASTRA N6E LAUNCH', 'n6b_diffusion_eval.py',
                          '--config configs\\n6e_highpower.json '
                          '--run runs\\n6e_highpower_b11',
                          'launch_n6e.log', 'configs\\n6e_highpower.json'),
    '监控N6C.bat': watch('DOASTRA N6C MONITOR', '', 'n6c_monitor_err.txt'),
    '监控N6D.bat': watch('DOASTRA N6D MONITOR', '--run runs\\n6d_highpower_b10', 'n6d_monitor_err.txt'),
    '监控N6E.bat': watch('DOASTRA N6E MONITOR', '--run runs\\n6e_highpower_b11', 'n6e_monitor_err.txt'),
    '发车N6F.bat': launch('DOASTRA N6F LAUNCH', 'n6f_train_eval.py', '', 'launch_n6f.log'),
    '监控N6F.bat': watch('DOASTRA N6F MONITOR', '--run runs\\n6f_d4000_b10', 'n6f_monitor_err.txt'),
    '链式N6D到N6F.bat': chain_bat(),
    '发车N7.bat': launch('DOASTRA N7 LAUNCH', 'n6b_diffusion_eval.py',
                         '--config configs\\n7_act_paired.json --run runs\\n7_act_paired',
                         'launch_n7.log', 'configs\\n7_act_paired.json'),
    '监控N7.bat': watch('DOASTRA N7 MONITOR', '--run runs\\n7_act_paired', 'n7_monitor_err.txt'),
    '链式N6F接N7.bat': n7_chain_bat(),
    '发车N8A.bat': stage_launcher('n8a', 'DOASTRA N8A LAUNCH', 'n6f_train_eval.py',
                                  'n8a_schedule_isolated_b10', 'n8a_schedule_isolated.json'),
    '发车N8B1000.bat': stage_launcher('n8b1000', 'DOASTRA N8B1000 LAUNCH', 'n6f_train_eval.py',
                                      'n8b_replicate_1000u_b10', 'n8b_replicate_1000u.json'),
    '发车N8B4000.bat': stage_launcher('n8b4000', 'DOASTRA N8B4000 LAUNCH', 'n6f_train_eval.py',
                                      'n8b_replicate_4000u_b10', 'n8b_replicate_4000u.json'),
    '监控N8A.bat': stage_monitor('n8a_schedule_isolated_b10', 'N8A'),
    '监控N8B1000.bat': stage_monitor('n8b_replicate_1000u_b10', 'N8B1000'),
    '监控N8B4000.bat': stage_monitor('n8b_replicate_4000u_b10', 'N8B4000'),
    '链式N8全序.bat': n8_chain_bat(),
    '发车N9.bat': launch('DOASTRA N9 LAUNCH', 'n9_spatial_eval.py',
                         '--config configs\\n9_spatial_response.json --confirm-frozen '
                         '--start-detached', 'launch_n9.log',
                         'configs\\n9_spatial_response.json'),
    '监控N9.bat': stage_monitor('n9_spatial_response', 'N9'),
    # The battery guard must not ride on operations/n9/entry.ps1: that file is part of the
    # frozen runtime source manifest, so giving it a Guard action would break resume identity.
    # The guard detaches itself on start, so a plain wrapper is enough.
    '守护N9电池.bat': COMMON + 'title DOASTRA N9 BATTERY GUARD\n'
        + 'rem Arms the low-battery guard: on battery at <=40% it writes the project-root STOP,\n'
        + 'rem so the campaign folds its budget and exits at the next batch boundary.\n'
        + 'rem The guard detaches itself; state in .runtime\\n9_battery_guard\\heartbeat.json.\n'
        + PY + ' -B scripts\\n9_battery_guard.py\n'
        + 'if errorlevel 1 (\n'
        + '  echo.\n'
        + '  echo GUARD FAILED TO START - read the message above.\n'
        + ') else (\n'
        + '  echo Guard armed and detached. Stop it with .runtime\\n9_battery_guard\\STOP.\n'
        + ')\n'
        + 'pause\n',
    '分析PF1证据台账.bat': analyse('DOASTRA PF-1 EVIDENCE LEDGER', 'pf1_ledger.py', ''),
    '分析PF2配对分析.bat': analyse('DOASTRA PF-2 PAIRED CONTRAST', 'pf2_paired.py', ''),
    '分析PF3契约审计.bat': analyse('DOASTRA PF-3 CONTRACT AUDIT', 'pf3_contract.py', ''),
    '分析PF4冻结N7设计.bat': analyse('DOASTRA PF-4 FREEZE N7 DESIGN', 'pf4_n7_matrix.py', '--freeze'),
    '分析PF4配对结果.bat': analyse('DOASTRA PF-4 N7 COMPARISONS', 'pf4_n7_matrix.py', '--analyze'),
    **dict(pf2_contrast_bat(name) for name in PF2_CONTRAST_ARGS),
    '分析PF4N8B跨种子.bat': analyse(
        'DOASTRA PF-4 N8B CROSS-SEED', 'pf4_n7_matrix.py',
        '--analyze --family n8b --package reports\\post_n8_closure_20260921'),
    **{f'暂停{key.upper()}.bat': pause_launcher(key, script, run)
       for key, (script, run) in PAUSE_STAGES.items()},
    '暂停N6C.bat': COMMON + 'title DOASTRA CAMPAIGN PAUSE\n'
        + PY + ' -B scripts\\n6c_batched_eval.py --pause\n'
        + 'echo Pause is honoured at the next batch boundary by any running campaign.\npause\n',
    '查看N6C.bat': COMMON + 'title DOASTRA N6C STATUS\n'
        + PY + ' -B scripts\\n6c_batched_eval.py --status\npause\n',
}

# N9 uses its dedicated control driver; legacy stages retain their existing wrappers.
FILES.update({name: ('@echo off\ncd /d "%~dp0"\n'
                     'powershell.exe -NoProfile -File "%~dp0operations\\n9\\entry.ps1" -Action '
                     + action + ('\nif errorlevel 1 pause\n' if action == 'Monitor' else '\npause\n'))
              for name, action in {'发车N9.bat': 'Start', '恢复N9.bat': 'Resume',
                                   '暂停N9.bat': 'Pause', '监控N9.bat': 'Monitor',
                                   '查看N9状态.bat': 'Status'}.items()})

# A body line may only begin with something cmd.exe can execute. A stray line here is the
# signature of an accidental escape sequence: a single backslash before 'n' in a path silently
# becomes a newline in the written file, which is how one monitor launcher lost its run path.
LINE_STARTS = ('@', 'rem ', 'set ', 'cd ', 'title ', 'echo', 'pause', 'if ', ')', '(', '"',
               'type ', 'exit ', 'powershell.exe ')


def validate_body(name: str, text: str) -> None:
    for number, line in enumerate(text.replace('\r\n', '\n').split('\n'), start=1):
        if not line.strip():
            continue
        if line.lstrip().startswith(LINE_STARTS):
            continue
        raise ValueError(f'{name} line {number} is not an executable batch line: {line!r}')


def write_all():
    """Generate every wrapper. Importing this module must not write files: the chain reads
    INTERPRETER and the isolation block from here, and an import is not a request to rebuild them.

    A file whose bytes are already current is left alone rather than rewritten, because cmd.exe
    reads a batch file by byte offset while it runs: rewriting the wrapper a live monitor window
    was started from can make that window resume in the middle of a line and execute a fragment of
    it, which is the same class of failure these bodies are kept ASCII and CRLF to avoid.
    """
    for name, text in FILES.items():
        validate_body(name, text)
        data = text.replace('\r\n', '\n').replace('\n', '\r\n').encode('ascii')
        path = ROOT / name
        if path.is_file() and path.read_bytes() == data:
            print(name, 'unchanged')
            continue
        path.write_bytes(data)
        raw = path.read_bytes()
        print(name, 'bytes', len(raw), 'crlf', raw.count(b'\r\n'), 'bare_lf',
              raw.count(b'\n') - raw.count(b'\r\n'), 'nonascii', sum(1 for b in raw if b > 127))


if __name__ == '__main__':
    write_all()
