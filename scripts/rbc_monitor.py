"""Read-only TUI for the skill-recovery stages. Closing this window never
stops a run.

One screen covers every stage family of the 2026-10-06 recovery cycle:

* the featured section is the most recently active ``runs/rbc_*`` run (or the
  one passed with ``--run``): heartbeat progress against the registered
  timeline, executed-lane physical error, pace and its source, the budget bar
  against the authorized cap, STOP/PAUSE/BUDGET_EXHAUSTED flags, and, for a
  finished training run, the selected checkpoint per its selection rule;
* probe runs additionally show the merged MECHANISM_PROBE sections measured;
* teacher-rollout / relabel runs show attempts vs qualified counts;
* dev-eval runs show the paired per-model success/stage summary;
* every other run of the cycle compresses to one line; the GPU telemetry line
  is raw nvidia-smi, not an admission decision.

This screen only reads files and never controls anything: Q closes the
monitor and nothing else; pausing is a STOP file placed in the run directory
(the Stop_RBC.bat helper does exactly that). Arrow keys and function keys are
consumed as whole prefixes and trigger nothing. An upgraded monitor requires
closing and reopening the window to load the new implementation.
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RESET = '\x1b[0m'
BOLD = '\x1b[1m'
DIM = '\x1b[2m'
GREEN = '\x1b[32m'
YELLOW = '\x1b[33m'
RED = '\x1b[31m'
CYAN = '\x1b[36m'

RUN_PREFIXES = ('rbc_spatial_', 'rbc_dev_', 'rbc_teacher_rollouts_',
                'rbc_relabel_', 'rbc_microfit_', 'deployment_fit_',
                'fte_bridge_', 'fte_chain_', 'fte_followup_', 'fte_correction_', 'fte_recovery_validation_')
PROBE_RUN = ROOT / 'reports/skill_recovery_20261006/probe_run'
PROBE_OUT = ROOT / 'reports/skill_recovery_20261006/MECHANISM_PROBE.json'


def read(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except (OSError, ValueError):
        return {}


def age(path):
    path = Path(path)
    if not path.exists():
        return None
    return time.time() - path.stat().st_mtime


def bar(fraction, width, fill='█', empty='░'):
    fraction = max(0.0, min(1.0, fraction or 0.0))
    filled = int(round(fraction * width))
    return fill * filled + empty * (width - filled)


def colored(text, color):
    return f'{color}{text}{RESET}'


def width_of(text):
    """CJK-aware display width so the rows align in a 65001 codepage."""
    try:
        return sum(2 if '\u4e00' <= ch <= '\u9fff' or
                   '\u3000' <= ch <= '\u303f' or
                   '\uff00' <= ch <= '\uffef' else 1 for ch in text)
    except TypeError:
        return len(text)


def pad(text, width):
    gap = width - width_of(text)
    return text + ' ' * max(0, gap)


def gpu_line():
    try:
        raw = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,memory.used,memory.total',
             '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10).stdout.strip()
        apps = subprocess.run(
            ['nvidia-smi', '--query-compute-apps=pid,used_memory',
             '--format=csv,noheader'],
            capture_output=True, text=True, timeout=10).stdout.strip()
        holders = [line for line in apps.splitlines()
                   if line.strip() and line.split(',')[0].strip() not in ('0', '4')]
        return f'GPU util/mem: {raw} | compute apps: {holders or "none"}'
    except (OSError, subprocess.TimeoutExpired):
        return 'GPU telemetry unavailable'


def fmt_seconds(seconds):
    if seconds is None:
        return '--'
    seconds = int(seconds)
    return f'{seconds // 3600}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}'


def candidate_runs():
    runs_dir = ROOT / 'runs'
    if not runs_dir.is_dir():
        return []
    rows = []
    for path in runs_dir.iterdir():
        if path.is_dir() and path.name.startswith(RUN_PREFIXES):
            rows.append(path)
    if PROBE_RUN.is_dir():
        rows.append(PROBE_RUN)
    return sorted(rows, key=lambda path: path.stat().st_mtime, reverse=True)


def stage_of(run):
    name = Path(run).name
    if name.startswith('fte_recovery_validation_'):
        return 'short recovery validation'
    if name.startswith('deployment_fit_contact_'):
        return 'deployment contact'
    if name.startswith('fte_followup_visual_'):
        return 'FTE visual response'
    if name.startswith('fte_followup_e2_'):
        return 'FTE E2 comparison'
    if name.startswith('fte_followup_'):
        return 'FTE plan followup'
    if name.startswith('fte_correction_'):
        return 'dev closed loop' if name.endswith('_dev') else 'FTE correction'
    if name.startswith('fte_bridge_') and name.endswith('_dev'):
        return 'dev closed loop'
    if name.startswith('deployment_fit_'):
        return 'deployment fit'
    if name.startswith('fte_bridge_'):
        return 'FTE-6 bridge'
    if name.startswith('fte_chain_'):
        return 'cycle chain'
    if name.startswith('rbc_spatial_'):
        return 'R-BC train'
    if name.startswith('rbc_dev_'):
        return 'dev closed loop'
    if name.startswith('rbc_teacher_rollouts_'):
        return 'teacher rollouts'
    if name.startswith('rbc_relabel_'):
        return 'state relabel'
    if name.startswith('rbc_microfit_') or str(run) == str(PROBE_RUN):
        return 'mechanism probe'
    return 'rbc run'


def status_flags(run):
    flags = []
    for name, color in (('STOP', RED), ('PAUSE_REQUEST.json', YELLOW),
                        ('BUDGET_EXHAUSTED.json', YELLOW)):
        if (Path(run) / name).exists():
            flags.append(colored(name.split('.')[0], color))
    heartbeat_age = age(Path(run) / 'heartbeat.json')
    if heartbeat_age is not None:
        heartbeat = read(Path(run) / 'heartbeat.json')
        terminal = heartbeat.get('status') in ('COMPLETE', 'PAUSED', 'BUDGET_EXHAUSTED', 'FAILED')
        if terminal:
            flags.append(colored(f"heartbeat {heartbeat['status']} ({int(heartbeat_age)}s ago)", DIM))
        elif heartbeat_age > 180:
            flags.append(colored(f'HEARTBEAT STALE {int(heartbeat_age)}s', RED))
        else:
            flags.append(colored('heartbeat fresh', GREEN))
    return flags or [colored('no heartbeat yet', DIM)]


def featured_lines(run):
    run = Path(run)
    lines = [colored(f'== {stage_of(run)}: {run.name} ==', CYAN)]
    budget = read(run / 'budget_ledger.json')
    auth = read(run / 'authorization.json')
    cap_s = float(auth.get('cap_hours') or 0) * 3600.0
    spent = float(budget.get('spent_seconds') or 0)
    if cap_s:
        lines.append(f'budget: {fmt_seconds(spent)} / {fmt_seconds(cap_s)}  '
                     f'[{bar(spent / cap_s, 30)}]')
    else:
        lines.append(f'budget: {fmt_seconds(spent)} (no authorization document)')

    heartbeat = read(run / 'heartbeat.json')
    result = read(run / 'RESULT.json')
    stage = stage_of(run)
    if stage == 'R-BC train':
        step = heartbeat.get('step', result.get('updates'))
        timeline = heartbeat.get('timeline_updates',
                                 result.get('timeline_updates')) or '--'
        elapsed = heartbeat.get('elapsed_seconds', result.get('elapsed_seconds'))
        pace = (elapsed / step) if (step and elapsed) else None
        eta = pace * (timeline - step) if pace and isinstance(timeline, int) \
            and step else None
        lines.append(
            f'step {step}/{timeline}  loss(norm) {heartbeat.get("loss_normalized", "--")}'
            f'  exec-lane MAE {heartbeat.get("executed_lane_mae_batch", "--")} mm'
            f'  pace {pace:.2f}s/update' if pace else
            f'step {step}/{timeline}  loss(norm) '
            f'{heartbeat.get("loss_normalized", "--")}')
        if eta is not None:
            lines.append(f'ETA (measured pace, {step} updates done): '
                         f'{fmt_seconds(eta)}')
        selection = result.get('selection') or {}
        if selection.get('selected'):
            lines.append(f"selected ({selection.get('kind')}): "
                         f"{Path(selection['selected']).name}")
    elif stage == 'teacher rollouts':
        receipt = read(run / 'TEACHER_ROLLOUT_RECEIPT.json')
        lines.append(f"attempts {receipt.get('attempts', '--')}"
                     f"/{receipt.get('attempts_requested', '--')}"
                     f"  qualified {receipt.get('qualified', '--')}"
                     f"  failed kept {receipt.get('failed_kept', '--')}")
    elif stage == 'state relabel':
        receipt = read(run / 'RELABEL_RECEIPT.json')
        lines.append(f"in-situ queries {receipt.get('query_attempts', '--')}"
                     f"/{ (receipt.get('caps') or {}).get('queries_total', '--')}"
                     f"  label_valid {receipt.get('label_valid_queries', '--')}"
                     f"  episodes {receipt.get('rollout_attempts', '--')}"
                     f"/{ (receipt.get('caps') or {}).get('episodes', '--')}")
        per_phase = receipt.get('per_phase') or {}
        if per_phase:
            spread = '  '.join(f"{phase}:{entry.get('attempts', 0)}"
                               for phase, entry in sorted(per_phase.items()))
            lines.append(f'phases: {spread}')
        lines.append(f"recovery_effect: {receipt.get('recovery_effect', '--')} "
                     '(not measured by collection by design)')
    elif stage == 'deployment fit':
        payload = read(run / 'DEPLOYMENT_FIT_DIAGNOSIS.json')
        lines.append(f"status {payload.get('run_status', '--')}  "
                     f"windows {payload.get('window_selection', {}).get('train_windows', '--')}"
                     f"/{payload.get('window_selection', {}).get('validation_windows', '--')}")
        for name, splits in (payload.get('results') or {}).items():
            for split, branches in splits.items():
                for branch, section in branches.items():
                    m = (section or {}).get('metrics') or {}
                    lines.append(f"{pad(name + '/' + split + '/' + branch, 34)} "
                                 f"MAE {m.get('mae_coord_mm', '--')}mm  "
                                 f"L1 {m.get('l1_action_mm', '--')}mm  "
                                 f"L2 {m.get('l2_action_mm', '--')}mm")
        for name, section in (payload.get('consistency') or {}).items():
            lines.append(f"train/serve {name}: mean|d| "
                         f"{section.get('mean_abs_diff_mm', '--')}mm  "
                         f"max|d| {section.get('max_abs_diff_mm', '--')}mm")
    elif stage == 'FTE-6 bridge':
        pointer = read(run / 'HEAD_POINTER.json')
        if pointer:
            lines.append(f"head checkpoint step {pointer.get('step', '--')}")
        manifest = read(run / 'FEATURES_MANIFEST.json')
        cached = sum(1 for entry in (manifest.get('episodes') or {}).values()
                     if entry.get('file'))
        if cached or manifest:
            lines.append(f"feature cache: {cached} episode file(s), "
                         f"dim {manifest.get('feature_dim', '--')}, "
                         f"extract {fmt_seconds(manifest.get('extraction_seconds'))}")
        for stage_name, filename in (('pilot', 'RESULT_FTE_PILOT.json'),
                                     ('full', 'RESULT_FTE_FULL.json')):
            result = read(run / filename)
            if result:
                screen = result.get('fit_screen') or {}
                coord = (screen.get('coord_mae_mm') or {})
                p95 = (screen.get('lane_l2_p95_mm') or {})
                lines.append(f"{pad(stage_name, 8)} {result.get('status', '--')} "
                             f"step {result.get('updates_done', '--')}"
                             f"/{result.get('updates_planned', '--')}  "
                             f"coordMAE {coord.get('value', '--')}"
                             f"(<{coord.get('threshold', '--')})  "
                             f"L2p95 {p95.get('value', '--')}"
                             f"(<{p95.get('threshold', '--')})")
        replay = read(run / 'REPLAY_TRAIN_INITIAL_STATES.json')
        if replay:
            lines.append(f"replay successes {replay.get('replay_successes', '--')}"
                         f"/{len(replay.get('episodes') or [])}")
        closed = read(run / 'FTE_CLOSED_LOOP_TRAIN_INITIAL_STATES.json')
        if closed:
            lines.append(f"train-state closed loop {closed.get('successes', '--')}"
                         f"/{len(closed.get('episodes') or [])}")
        perturb = read(run / 'FTE_ACTION_PERTURBATION.json')
        if perturb:
            summary = perturb.get('summary') or {}
            for level in sorted(summary, key=float):
                entry = summary[level]
                lines.append(
                    f"perturb {pad(level + 'mm', 7)} success "
                    f"{entry.get('successes', '--')}/{entry.get('cells', '--')} "
                    f"(injected mean {entry.get('mean_abs_offset_mm', '--')}mm)")
            lines.append('  injected noise != student error; no rate here is a '
                         'capability claim')
        cost = read(run / 'FTE_BRIDGE_COST.json')
        if cost:
            latency = cost.get('chunk_latency_ms') or {}
            lines.append(
                f"cost: resident {cost.get('resident_parameters_total', '--')} "
                f"params = encoder {cost.get('conditioning_encoder_parameters', '--')}"
                f" + denoiser {cost.get('denoiser_parameters_resident', '--')}"
                f" + head {cost.get('head_parameters', '--')}, "
                f"chunk p50/p95 {latency.get('p50', '--')}/"
                f"{latency.get('p95', '--')}ms over "
                f"{cost.get('windows_measured', '--')} windows")
            lines.append(f"  lightweight claim: {cost.get('lightweight_claim', '--')}")
        diagnostic = read(run / 'TRUTH_STATE_DIAGNOSTIC.json')
        if diagnostic:
            learned = (diagnostic.get('learned_head_fit_screen') or {})
            base = (diagnostic.get('constant_baseline_same_targets') or {})
            lines.append(
                f"E1 privileged ceiling: learned L2p95 "
                f"{learned.get('lane_l2_p95_mm', '--')}mm vs constant "
                f"{base.get('lane_l2_p95_mm', '--')}mm on "
                f"{diagnostic.get('updates_done', '--')} updates")
            lines.append('  privileged inputs only - NOT a student or vision result')
        events = read(run / 'PAUSE_EVENTS.json')
        for event in (events.get('events') or [])[-2:]:
            if event.get('event') == 'resumed':
                lines.append(f"resumed {event.get('utc')} from "
                             f"{event.get('resumed_from')} "
                             f"({event.get('stage')}, budget used "
                             f"{fmt_seconds(event.get('budget_used_s_at_resume'))})")
            else:
                lines.append(f"pause requested {event.get('utc')} "
                             f"({event.get('stage')})")
    elif stage == 'short recovery validation':
        heartbeat = read(run / 'heartbeat.json')
        final = read(run / 'FINAL.json')
        lines.append(f"status {final.get('status', heartbeat.get('status', '--'))}")
        lines.append(f"{heartbeat.get('phase', '--')} {heartbeat.get('arm', '--')} "
                     f"seed {heartbeat.get('seed', '--')} step {heartbeat.get('episode_step', '--')}")
        lines.append(f"committed {heartbeat.get('episodes_done', '--')}/{heartbeat.get('episodes_planned', '--')}")
        for phase in ('screen', 'confirmation'):
            result = read(run / phase / 'RESULT.json')
            if result:
                for arm, summary in (result.get('summary') or {}).items():
                    if arm != 'paired':
                        lines.append(f"{phase}/{arm}: {summary.get('successes')}/{summary.get('valid')}")
                primary = result.get('primary_assistance_vs_replan') or {}
                lines.append(f"primary gain {primary.get('difference_pp')}pp; p={primary.get('exact_two_sided_mcnemar_p')}")
        lines.append('Pause_RecoveryValidation.bat / Resume_RecoveryValidation.bat')
    elif stage == 'deployment contact':
        result = read(run / 'CONTACT_STAGE_METRICS.json')
        lines.append(f"contact report: {result.get('status', '--')}")
        for model, splits in (result.get('models') or {}).items():
            section = ((splits.get('train') or {}).get('deploy_eval') or {})
            for phase, entry in (section.get('per_contact_stage') or {}).items():
                lines.append(f"{model}/{phase}: {entry.get('windows')} windows, "
                             f"coordinate MAE {(entry.get('metrics') or {}).get('mae_coord_mm')}mm")
    elif stage == 'FTE visual response':
        result = read(run / 'VISUAL_RESPONSE.json')
        lines.append(f"visual response: {result.get('status', '--')}  {len(result.get('rows') or [])}/4 physical pairs")
        lines.append('Fixed joints/object; target x shifted +/-10mm; action response only')
    elif stage == 'FTE E2 comparison':
        heartbeat = read(run / 'heartbeat.json')
        lines.append(f"model {heartbeat.get('model', '--')}  episodes "
                     f"{heartbeat.get('episodes_done', '--')}/{heartbeat.get('episodes_planned', 12)}")
        result = read(run / 'E2_RESULT.json')
        for name, summary in (result.get('summary') or {}).items():
            if name != 'paired':
                lines.append(f"{name}: {summary.get('successes', '--')}/{summary.get('valid', '--')}")
        lines.append('Pause_PlanE2.bat / Resume_PlanE2.bat')
    elif stage == 'FTE plan followup':
        state = read(run / 'FOLLOWUP_STATE.json')
        lines.append(f"plan status: {state.get('status', '--')}  branch {state.get('branch', '--')}")
        lines.append(f"stage: {state.get('current_stage', '--')}  PID {state.get('child_pid', '--')}")
        for name, record in (state.get('stages') or {}).items():
            lines.append(f"  {pad(name, 26)} {record.get('status', '--')}")
        lines.append('Pause_FTE_FullPlan.bat / Resume_FTE_FullPlan.bat')
    elif stage == 'FTE correction':
        heartbeat = read(run / 'heartbeat.json')
        lines.append(f"{heartbeat.get('stage', '--')} step {heartbeat.get('step', '--')}/"
                     f"{heartbeat.get('updates_target', '--')}")
    elif stage == 'cycle chain':
        state = read(run / 'CHAIN_STATE.json')
        lines.append(f"chain status: {state.get('status', '--')}")
        lines.append(f"active stage: {state.get('current_stage', '--')}  "
                     f"worker PID: {state.get('child_pid', '--')}")
        if state.get('current_run'):
            lines.append(f"stage run: {state['current_run']}")
        for record in state.get('stages') or []:
            tag = record.get('status', '--')
            color = GREEN if tag == 'COMPLETE' else (
                YELLOW if tag in ('PAUSED', 'BUDGET_EXHAUSTED') else DIM)
            lines.append(f"  {pad(record.get('name', '?'), 20)} "
                         f"{colored(tag, color)}"
                         + (f"  {record.get('gate_reason', '')}"[:60]
                            if record.get('gate_reason') else ''))
    elif stage == 'dev closed loop':
        heartbeat = read(run / 'heartbeat.json')
        if heartbeat:
            lines.append(f"episodes {heartbeat.get('episodes_done', '--')}/"
                         f"{heartbeat.get('episodes_planned', '--')}  "
                         f"model {heartbeat.get('model', '--')} reset {heartbeat.get('reset_seed', '--')}")
        payload = read(run / 'DEV_CLOSED_LOOP.json')
        summary = payload.get('summary') or {}
        for model, entry in summary.items():
            if model == 'paired':
                continue
            lines.append(f"{pad(model, 8)} success {entry.get('successes', '--')}/"
                         f"{entry.get('valid', '--')}  stages {entry.get('stages', '--')}")
        if 'paired' in summary:
            lines.append(f"paired: {summary['paired']}")
    else:  # mechanism probe
        payload = read(PROBE_OUT)
        sections = payload.get('sections_measured_this_run') or []
        lines.append(f"MECHANISM_PROBE sections measured: {sections or 'none yet'}")
        decision = (payload.get('decision') or {}).get('supported_mechanism')
        if isinstance(decision, dict):
            lines.append('decision: ' + decision.get('statement', '')[:100] + '...')
    if stage == 'mechanism probe' and (run / 'TEACHER_SAMPLES.npz').exists():
        lines.append('teacher samples NPZ present')
    lines.append('flags: ' + '  '.join(status_flags(run)))
    return lines


def snapshot(featured=None):
    lines = [colored('R-BC skill recovery monitor - read only (Q closes the '
                     'monitor, runs keep going)', BOLD)]
    lines.append(gpu_line())
    runs = candidate_runs()
    now = time.strftime('%Y-%m-%d %H:%M:%S')
    lines.append(f'watching {len(runs)} run director{"y" if len(runs) == 1 else "ies"}'
                 f'  |  {now}')
    lines.append('')
    featured_run = Path(featured) if featured else (runs[0] if runs else None)
    hidden = 0
    for run in runs:
        if run != featured_run:
            heartbeat_age = age(run / 'heartbeat.json')
            fresh = heartbeat_age is not None and heartbeat_age < 180
            heartbeat = read(run / 'heartbeat.json')
            running = fresh and heartbeat.get('status') == 'RUNNING'
            tag = colored('ACTIVE', GREEN) if running else colored(
                heartbeat.get('status', 'idle'), DIM)
            lines.append(f'  {pad(stage_of(run), 18)} {pad(run.name, 44)} {tag}')
            hidden += 1
    if hidden:
        lines.append('')
    if featured_run is not None:
        lines.extend(featured_lines(featured_run))
    else:
        lines.append('no rbc_* runs yet - launch a stage via its Launch_RBC_*.bat')
    lines.append('')
    lines.append(colored('launch order & stage durations: '
                         'reports/skill_recovery_20261006/LAUNCH_ORDER_20261006.md',
                         DIM))
    return lines


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', type=Path, default=None,
                    help='feature this run directory (default: most recent)')
    ap.add_argument('--snapshot', action='store_true',
                    help='print one frame and exit instead of looping')
    a = ap.parse_args()
    if os.name == 'nt':
        import ctypes
        kernel = ctypes.windll.kernel32
        handle = kernel.GetStdHandle(-11)
        mode = ctypes.c_ulong()
        if kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            kernel.SetConsoleMode(handle, mode.value | 4)  # enable VT
    if a.snapshot:
        print('\n'.join(snapshot(a.run)))
        return 0
    frame = 0
    try:
        while True:
            width, height = shutil.get_terminal_size((110, 40))
            print('\x1b[H\x1b[2J'
                  + '\n'.join(line[:width - 1] for line in snapshot(a.run)
                              [:height - 1]), flush=True)
            if os.name == 'nt':
                import msvcrt
                if msvcrt.kbhit():
                    key = msvcrt.getwch()
                    if key in ('\x00', '\xe0'):
                        msvcrt.getwch()  # consume scan-code prefix as a whole
                    elif key.lower() == 'q':
                        break
            frame += 1
            time.sleep(2)
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
