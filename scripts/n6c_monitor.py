"""Read-only N6C TUI: batched group-b diffusion evaluation, one node table plus a live ETA.

Structure mirrors scripts/n6_monitor.py, which is the project's convention for a campaign
monitor (docs/OPS_PIPELINE_PROFILE.md: single state writer, observers read-only, one nX
pipeline script plus one nX-monitor reader). scripts/n6c_batched_eval.py stays the only
process that writes anything under runs/; this file never opens a file for writing, never
signals a process and never touches STOP.

Deliberate robustness rules, because a monitor that dies mid-run is worse than none:
  - every state read swallows OSError/ValueError and keeps the previous frame, so the brief
    sharing window that Windows atomic-replace creates can never close this window;
  - `--snapshot` prints one plain frame and exits, which works over a pipe or any non-tty;
  - output is ASCII except the pause/resume hint line, so a cp936 console still renders it.
"""
import argparse
import datetime
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]

if os.name == 'nt':
    import ctypes
    _k = ctypes.windll.kernel32

RESET, DIM, BOLD = '\x1b[0m', '\x1b[2m', '\x1b[1m'
CYAN, GREEN, YELLOW, RED, MAGENTA = '\x1b[36m', '\x1b[32m', '\x1b[33m', '\x1b[31m', '\x1b[35m'

STATE = {'bad': 0}


def colored(text, code):
    return code + text + RESET if os.name == 'nt' else text


def read(path):
    try:
        with open(path, encoding='utf-8-sig') as handle:
            value = json.load(handle)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        STATE['bad'] += 1
        return {}


def verdict_of(run, node_id):
    path = run / node_id / 'gate.json'
    return read(path).get('verdict') if path.exists() else None


def elapsed_of(run, node_id):
    path = run / node_id / 'elapsed.json'
    return read(path).get('seconds', 0.) if path.exists() else 0.


def episodes_of(run, node_id):
    folder = run / node_id / 'episodes'
    return len(list(folder.glob('*.json'))) if folder.is_dir() else 0


def bar(done, total, width=16):
    if not total:
        return '-' * width
    filled = max(0, min(width, int(round(width * done / total))))
    return '#' * filled + '.' * (width - filled)


def gpu_line():
    try:
        out = subprocess.run(['nvidia-smi',
                              '--query-gpu=utilization.gpu,temperature.gpu,clocks.sm,memory.used',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=5)
        util, temp, clock, mem = [x.strip() for x in out.stdout.strip().split(',')]
        throttled = ''
        if int(temp) >= 78:
            throttled = ' ' + colored('(thermal)', YELLOW)
        return f'GPU {util}% {temp}C {clock}MHz {int(mem) // 1024}.{int(mem) % 1024 * 10 // 1024}GiB' + throttled
    except Exception:
        return 'GPU n/a'


def system_line():
    try:
        import psutil
        ram = f'RAM free {psutil.virtual_memory().available / 2 ** 30:.1f}GiB'
    except Exception:
        ram = 'RAM free ?'
    return f'{ram}   disk free {shutil.disk_usage(ROOT).free / 2 ** 30:.0f}GiB'


def eta_of(run, plan):
    """(seconds left, per-node seconds, measured?) from committed times first, live rate second."""
    done = [n for n in plan if verdict_of(run, n) == 'PASS']
    remaining = [n for n in plan if verdict_of(run, n) != 'PASS']
    per_node = [elapsed_of(run, n) for n in done if elapsed_of(run, n)]
    average = sum(per_node) / len(per_node) if per_node else None
    if not remaining:
        return 0., average, True
    live = read(run / remaining[0] / 'progress.json')
    projection = None
    left = 0.
    if live.get('tick') and live.get('batch_elapsed_s'):
        rate = live['batch_elapsed_s'] / live['tick']
        ticks_left = ((live.get('batches', 1) - live.get('batch_number', 1)) * live.get('tick_limit', 1000)
                      + (live.get('tick_limit', 1000) - live['tick']))
        left = max(0, ticks_left) * rate
        projection = live.get('batches', 1) * live.get('tick_limit', 1000) * rate
    per_node_estimate = average or projection
    if per_node_estimate is None:
        return None, None, False
    if projection is None:
        left = per_node_estimate
    left += max(0, len(remaining) - 1) * per_node_estimate
    return left, per_node_estimate, average is not None


def tail_of(path, characters=180):
    """Last non-empty lines of a child log, for the 'why did it stop' line."""
    try:
        size = os.path.getsize(path)
        with open(path, encoding='utf-8', errors='replace') as handle:
            handle.seek(max(0, size - 8192))
            text = handle.read()
    except OSError:
        return 'log unreadable'
    lines = [x.strip() for x in text.splitlines() if x.strip()]
    return ' / '.join(lines[-2:])[-characters:] if lines else 'log empty'


def node_done_train(receipt, node):
    """A training receipt is done when it reports COMPLETE, trained and the full update count.

    train_diffusion writes updates/status/trained into terminal.json and adds total_updates only to
    heartbeat.json, so accept either key name.
    """
    reached = receipt.get('updates', receipt.get('total_updates'))
    return (receipt.get('status') == 'COMPLETE' and receipt.get('trained') is True
            and reached == node.get('updates'))


def train_state(run, nodes, config):
    """(done, total, seconds_left) for training nodes, priced by the config's own s/update."""
    trains = [n for n in nodes if n.get('kind') == 'train']
    per_update = config.get('seconds_per_update') or 0.
    done, left = 0, 0.
    for node in trains:
        terminal = read(run / node['id'] / 'terminal.json')
        complete = node_done_train(terminal, node)
        done += bool(complete)
        if not complete and per_update:
            heartbeat = read(run / node['id'] / 'heartbeat.json')
            reached = heartbeat.get('updates', 0) if heartbeat.get('status') == 'RUNNING' else 0
            left += max(0, node.get('updates', 0) - reached) * per_update
    return done, len(trains), left


def stage_view(config):
    """Episodes per cell and the campaign hour budget, from whichever shape this stage registers.

    A stage that maps a matrix (N9: 13 conditions x 6 checkpoints x 100 fresh resets) keeps those
    numbers under `evaluation` and `budget` rather than the flat `eval_count`/`total_hours` of a
    train-and-evaluate stage. Reading only the flat keys would print "20 episodes/cell" and a '?'
    budget over a run that is really doing 100 per cell against a 72-hour cap, which is the wrong
    answer presented confidently.
    """
    c = config or {}
    evaluation = c.get('evaluation') or {}
    budget = c.get('budget') or {}
    expected = c.get('eval_count') or evaluation.get('count_per_cell') or 20
    hours = c.get('total_hours') if c.get('total_hours') is not None \
        else budget.get('total_active_hours_cap', '?')
    max_steps = c.get('max_steps') or evaluation.get('max_steps') or 1000
    return expected, hours, max_steps


def stage_description(config):
    """What a stage measures, read from its own registered config.

    This used to be a literal 'group-b diffusion evaluation  batch=?', which labelled the serial ACT
    anchor cells as diffusion and reported an unknown batch size, because the batched runner's config
    carries `batch` and the ACT runner's does not.
    """
    c = config or {}
    if c.get('schema') == 'n9-spatial-response-v1':
        evaluation = c.get('evaluation') or {}
        batched = [m for m in c.get('models') or [] if m.get('batch', 1) > 1]
        serial = [m for m in c.get('models') or [] if m.get('batch', 1) == 1]
        parts = [f"{len(c.get('conditions') or [])} spatial conditions x "
                 f"{len(c.get('models') or [])} checkpoints",
                 f"{evaluation.get('count_per_cell', '?')} resets/cell",
                 f"{evaluation.get('num_cells', '?')} cells "
                 f"{evaluation.get('num_episodes', '?')} episodes",
                 f'{len(serial)} serial ACT + {len(batched)} batched Diffusion'
                 if batched and serial else
                 (f'batched B={batched[0]["batch"]}' if batched else 'serial')]
        return '  '.join(str(part) for part in parts)
    policy = c.get('policy') or c.get('mode') or '?'
    mode = c.get('mode')
    if mode and mode != policy:
        policy = f'{policy}/{mode}'
    batch = (f'batched B={c["batch"]}' if c.get('batch') else
             ('serial' if c.get('workers', 1) == 1 else f'workers={c.get("workers")}'))
    roles = '+'.join(c.get('roles') or []) or 'final'
    parts = [policy, str(c.get('condition') or '?'), batch,
             f'{c.get("eval_count", "?")} episodes/cell', f'role {roles}']
    if c.get('updates'):
        schedule = c.get('schedule_updates')
        # N8-A trains the baseline number of updates but stretches the cosine, so a header that
        # printed only '1000 updates' would make it indistinguishable from the N6D cells it is
        # being compared against.
        parts.append(f'{c["updates"]} updates'
                     + (f' (cosine over {schedule})' if schedule and schedule != c['updates'] else ''))
    return '  '.join(parts)


# Pause and snapshot hints are derived from what is on disk. The footer used to print
# "暂停N6C.bat 或 暂停N6D.bat" while 暂停N6D.bat did not exist, and "run.ps1 n8a --status" while
# run.ps1 has no n8 branch: a hint that names something nobody has teaches the operator to ignore
# hints. tests/test_bat_launchers.py checks this helper against the launcher generator.
PAUSE_WRAPPER = '暂停{tag}.bat'
SNAPSHOT_RUNNERS = {
    'N6C': 'n6c_batched_eval.py',
    'N6D': 'n6c_batched_eval.py',
    'N6E': 'n6b_diffusion_eval.py',
    'N6F': 'n6f_train_eval.py',
    'N7': 'n6b_diffusion_eval.py',
    'N8A': 'n6f_train_eval.py',
    'N8B1000': 'n6f_train_eval.py',
    'N8B4000': 'n6f_train_eval.py',
    'N9': 'n9_spatial_eval.py',
}


def control_hint(run, tag):
    """One footer line naming a pause wrapper and a snapshot command that really exist."""
    pause = PAUSE_WRAPPER.format(tag=tag)
    if not (ROOT / pause).is_file():
        pause = '暂停N6C.bat'  # legacy stages share the same project-wide STOP marker
    script = SNAPSHOT_RUNNERS.get(tag)
    if script and (ROOT / 'scripts' / script).is_file():
        command = f'python -B scripts/{script} --status --run runs/{run.name}'
    else:
        command = f'python -B scripts/n6c_monitor.py --snapshot --run runs/{run.name}'
    return (f'发车{tag}.bat: start or resume this run | {pause}: pause at the next work unit - '
            f'training at an optimizer boundary, evaluation at a batch boundary, one shared STOP '
            f'marker | {command}: one JSON snapshot')


def snapshot(run):
    """One frame as a list of lines. Reads only; expects the run dir to exist."""
    tag = run.name.split('_')[0].upper()
    manifest = read(run / 'manifest.json')
    if not manifest:
        return [colored(f'{tag}  waiting for {run.name}/manifest.json - '
                        f'start it with 发车{tag}.bat, or re-check with --snapshot', YELLOW)]
    c = manifest.get('config', {})
    hb = read(run / 'heartbeat.json')
    state = read(run / 'state.json')
    plan_nodes = manifest.get('plan', [])
    plan = [n['id'] for n in plan_nodes if n.get('kind', 'eval') == 'eval']
    trains_done, trains_total, train_left = train_state(run, plan_nodes, c)
    expected, hours_budget, max_steps = stage_view(c)
    live_node = hb.get('node') or hb.get('cell', '')
    used = state.get('used_seconds', hb.get('used_seconds', 0.))
    if state.get('active_since'):
        used += max(0., time.time() - state['active_since'])
    left, per_node, measured = eta_of(run, plan)
    if left is not None:
        left += train_left
    if left is None:
        eta = colored('measuring', DIM)
    elif left == 0:
        eta = colored('all nodes done', GREEN)
    else:
        finish = datetime.datetime.now() + datetime.timedelta(seconds=left)
        eta = (colored(f'ETA {left / 3600:.1f}h -> {finish:%H:%M}', BOLD)
               + colored(' 本地', DIM))
    status = hb.get('status', '?')
    status_color = {'RUNNING': CYAN, 'PAUSED': YELLOW, 'FAILED': RED}.get(status, MAGENTA)
    lines = [colored(f'{tag}  {stage_description(c)}  '
                     f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S} 本地', BOLD),
             (f'run {run.name}   ' + colored(f'status {status:<12}', status_color)
              + f'   node {live_node or "-":<38}   budget {used / 3600:.2f}/{hours_budget}h'),
             f'{gpu_line()}   {system_line()}',
             eta + colored(f'   per-node {f"{per_node / 60:.1f}min " + ("measured" if measured else "projected") if per_node else "measuring"}', DIM)
             + colored(f'   nodes {sum(1 for n in plan if verdict_of(run, n) == "PASS")}/{len(plan)} PASS', DIM)
             + (colored(f'   trains {trains_done}/{trains_total}', DIM) if trains_total else '')
             + colored(f'   STOP {"requested" if (ROOT / "STOP").exists() else "no"}', DIM)]
    if status in ('FAILED', 'PAUSED', 'TOTAL_BUDGET', 'NODE_BUDGET') and hb.get('log'):
        reason = (f'{status} node {hb.get("node", "-")} exit {hb.get("exit_code", "?")}   '
                  f'{Path(hb["log"]).name}: ' + colored(tail_of(hb['log']), RED if status == 'FAILED' else YELLOW))
        lines.append(colored('last stop: ', DIM) + reason)
        lines.append(colored('           : ', DIM)
                     + 'fix the cause, then 发车N6C.bat resumes from the last PASSed node')
    lines += ['']
    header = (colored(f'{"NODE":<38} {"EPISODES":<19} {"BATCH":>5} {"TICK":>9}  {"VERDICT":>7}  '
                      f'{"ELAPSED":>8}  SUCCESS', DIM))
    lines.append(header)
    lines.append(colored('-' * 107, DIM))
    for node in manifest.get('plan', []):
        node_id = node['id']
        is_live = node_id == live_node
        if node.get('kind') == 'train':
            hb_node = read(run / node_id / 'heartbeat.json')
            terminal = read(run / node_id / 'terminal.json')
            updates = terminal.get('updates', terminal.get('total_updates', hb_node.get('updates', 0)))
            colour = GREEN if node_done_train(terminal, node) else (
                CYAN if is_live else DIM)
            lines.append(colored(f'{node_id:<38} ', colour)
                         + f'{"TRAIN":<19} {str(updates) + "/" + str(node.get("updates")):>6} upd '
                         + colored(f'{(hb_node.get("status") or "-"):>7}', colour)
                         + f'  {elapsed_of(run, node_id) / 60:>6.1f}m'
                         + (colored('   <== running', CYAN) if is_live else ''))
            continue
        gate = verdict_of(run, node_id)
        prog = read(run / node_id / 'progress.json')
        is_live = is_live and gate != 'PASS'
        done = episodes_of(run, node_id)
        tick = f"{prog.get('tick', 0):>4}/{prog.get('tick_limit', max_steps)}" if is_live else '    -'
        batch = f"{prog.get('batch_number', 0)}/{prog.get('batches', 0)}" if is_live else '  -'
        successes = '' if is_live else str(read(run / node_id / 'gate.json').get('successes', ''))
        seconds = elapsed_of(run, node_id) or (read(run / node_id / 'heartbeat.json').get('seconds', 0.)
                                               if is_live else 0.)
        colour = GREEN if gate == 'PASS' else (RED if gate else (CYAN if is_live else DIM))
        lines.append(colored(f'{node_id:<38} ', colour)
                     + f'{bar(done, expected)} {done:>2}/{expected:<3} {batch:>5}  {tick:>9}  '
                     + colored(f'{(gate or "-"):>7}', colour)
                     + f'  {seconds / 60:>6.1f}m  {successes}'
                     + (colored('   <== running', CYAN) if is_live else ''))
    footer = ['', colored('q: close this monitor only - it never stops the computation', DIM),
              colored(control_hint(run, tag), DIM),
              colored('Records commit per batch, so a node jumps by the batch size; the tick '
                      'counter refreshes every 25 steps.', DIM)]
    if STATE['bad']:
        footer.append(colored(f'{STATE["bad"]} state reads retried (writer was mid-refresh)', YELLOW))
    return lines


def enable_vt():
    if os.name != 'nt':
        return
    handle = _k.GetStdHandle(-11)
    mode = ctypes.c_ulong()
    if _k.GetConsoleMode(handle, ctypes.byref(mode)):
        _k.SetConsoleMode(handle, mode.value | 4)


def main():
    ap = argparse.ArgumentParser(description='Read-only N6C monitor')
    ap.add_argument('--run', type=Path, default=ROOT / 'runs/n6c_batched_eval_b10')
    ap.add_argument('--snapshot', action='store_true', help='print one frame and exit')
    ap.add_argument('--interval', type=float, default=2.)
    args = ap.parse_args()
    run = args.run if args.run.is_absolute() else ROOT / args.run
    lines = snapshot(run)
    if args.snapshot or not sys.stdin.isatty():
        print('\n'.join(line for line in lines), flush=True)
        return
    enable_vt()
    sys.stdout.write('\x1b[?1049h')
    try:
        while True:
            width, height = shutil.get_terminal_size((110, 32))
            lines = snapshot(run)
            if len(lines) > height - 1:
                focus = next((i for i, line in enumerate(lines) if '<== running' in line), 5)
                room = max(1, height - 8)
                start = max(5, focus - room // 2)
                lines = (lines[:5] + lines[start:start + room]
                         + [colored('Window truncated: widen the console for all 8 nodes', DIM)])
            sys.stdout.write('\x1b[H\x1b[J' + '\n'.join(line[:width - 1] for line in lines[:height - 1])
                             + '\x1b[J\n')
            sys.stdout.flush()
            if os.name == 'nt':
                import msvcrt
                try:
                    if msvcrt.kbhit() and msvcrt.getwch().lower() == 'q':
                        return
                except OSError:
                    pass
            if read(run / 'terminal.json').get('status') == 'COMPLETE':
                time.sleep(args.interval * 3)
                return
            time.sleep(args.interval)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write('\x1b[?1049l\x1b[0m')
        sys.stdout.flush()


if __name__ == '__main__':
    main()
