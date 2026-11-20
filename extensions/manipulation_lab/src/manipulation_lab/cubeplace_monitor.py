"""Read-only operation monitor; every key except Q is ignored."""
import argparse
import json
import os
import shutil
import subprocess
import time
import unicodedata

from .storage import inside, read_json
from .telemetry import read_progress

_gpu_cache = (0., None)


def gpu_snapshot():
    global _gpu_cache
    if time.monotonic() - _gpu_cache[0] >= 10:
        try:
            query = subprocess.run(['nvidia-smi', '--query-gpu=memory.free,utilization.gpu', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=2, check=True)
            free, utilization = map(int, query.stdout.strip().splitlines()[0].split(','))
            value = {'free_mib': free, 'utilization_percent': utilization}
        except (OSError, ValueError, IndexError, subprocess.SubprocessError):
            value = None
        _gpu_cache = (time.monotonic(), value)
    return _gpu_cache[1]


def optional_json(path):
    try:
        return read_json(path) if path.exists() else None
    except (OSError, ValueError):
        return None


def snapshot(operation):
    operation = inside(operation)
    request = read_json(operation / 'request.json')
    if request.get('kind') not in ('cubeplace_memory', 'cubeplace_horizon', 'cubeplace_placement', 'cubeplace_ablation',
                                   'cubeplace_provenance', 'cubeplace_residual'):
        raise ValueError('Selected operation is not a supported CubePlace task')
    progress = read_progress(operation)
    state_path = operation / 'state.json'
    state = optional_json(state_path)
    current = None
    units = []
    for unit in request['plan']['units']:
        child = read_progress(unit['run'])
        units.append({'id': unit['id'], 'label': unit.get('label', unit['id']), 'kind': unit['kind'],
                      'progress': child, 'run': unit['run'], 'total': unit.get('episode_cap', 0),
                      'execution_steps': unit.get('execution_steps'), 'cap_seconds': unit.get('active_cap_seconds'),
                      'feedback_mode': unit.get('feedback', {}).get('mode')})
    if progress and progress.get('unit'):
        unit = next((u for u in request['plan']['units'] if u['id'] == progress['unit']), None)
        if unit:
            current = read_progress(unit['run'])
    return {'operation': str(operation), 'kind': request['kind'], 'gpu': gpu_snapshot(),
            'progress': progress, 'unit_progress': current, 'state': state, 'units': units,
            'title': request['plan'].get('title', 'CubePlace 控制记忆（历史任务）'),
            'episode_cap': request['plan'].get('episode_cap'),
            'disk_free_bytes': shutil.disk_usage(operation).free,
            'stage_budget': optional_json(operation / 'cubeplace_budget.json'),
            'heartbeat_age_seconds': time.time() - (current or progress)['updated_at'] if (current or progress) else None,
            'pause_requested': (operation / 'STOP').exists(),
            'log': str(operation / 'coordinator.log'),
            'meaning': 'Read-only; old heartbeat requires process verification, not an automatic restart'}


LABELS = {'READY_FOR_EXPLICIT_LAUNCH': '准备完成，等待发车', 'PREPARATION_INCOMPLETE': '准备验收未通过',
          'STARTING': '预检 / 加载', 'LOADING': '模型加载', 'RUNNING': '运行中', 'COMPLETE': '已完成',
          'PAUSED': '已暂停', 'FAILED': '失败', 'BUDGET_EXHAUSTED': '预算耗尽', 'NOT_STARTED': '未开始'}


def cell(value, width):
    text = str(value)
    result, used = '', 0
    for c in text.replace('\n', ' '):
        step = 2 if unicodedata.east_asian_width(c) in ('F', 'W') else 1
        if used + step > width:
            break
        result += c
        used += step
    return result + ' ' * (width - used)


def duration(seconds):
    if seconds is None:
        return '未知'
    return f'{int(seconds)//60:02d}:{int(seconds)%60:02d}'


def render(data, width=112):
    width = max(48, min(width, 140))
    p = data.get('progress') or {}
    state = data.get('state') or {}
    terminal = state.get('status') in ('FAILED', 'COMPLETE', 'PAUSED', 'BUDGET_EXHAUSTED')
    status = state.get('status') if terminal else p.get('status', state.get('status', 'NOT_STARTED'))
    child = data.get('unit_progress') or {}
    if data['pause_requested'] and status not in ('COMPLETE', 'PAUSED', 'FAILED', 'BUDGET_EXHAUSTED'):
        status_label = '暂停请求中：等当前安全边界保存'
    else:
        status_label = LABELS.get(status, status)
    rows = data.get('units', [])
    total = len(rows)
    completed = sum((r.get('progress') or {}).get('status') == 'COMPLETE' for r in rows)
    fraction = completed / total if total else 0
    bar = '#' * int(fraction * 28) + '-' * (28 - int(fraction * 28))
    budget = data.get('stage_budget') or {}
    used = budget.get('session_seconds', p.get('elapsed_seconds'))
    cap = budget.get('cap_seconds', p.get('budget_seconds'))
    age = data.get('heartbeat_age_seconds')
    gpu = data.get('gpu')
    resource = f'GPU空闲显存：{gpu["free_mib"]} MiB / 利用率：{gpu["utilization_percent"]}%' if gpu else 'GPU遥测：未知'
    remaining = max(0, cap - used) if cap is not None and used is not None else None
    # Estimate only after a completed unit of every pending kind/horizon is observed.
    measured = {}
    for r in rows:
        q = r.get('progress') or {}
        if q.get('status') == 'COMPLETE' and q.get('done', 0) > 0:
            measured[(r['kind'], r.get('execution_steps'), r.get('feedback_mode'))] = q['elapsed_seconds'] / q['done']
    pending = [r for r in rows if (r.get('progress') or {}).get('status') != 'COMPLETE']
    eta = 0.
    for r in pending:
        unit_rate = measured.get((r['kind'], r.get('execution_steps'), r.get('feedback_mode')))
        if unit_rate is None:
            eta = None
            break
        q = r.get('progress') or {}
        eta += unit_rate * max(0, q.get('total', r['total']) - q.get('done', 0))
    eta_text = duration(eta) + '（已完成同类单元速度估算，含加载；不含资源等待）' if eta is not None else '未知（需同类H1/H4单元实测速率）'
    if eta is None and data.get('kind') == 'cubeplace_placement':
        eta_text = '未知（需原H4/延迟/对准单元实测速率）'
    heartbeat = f'{age:.1f}s' if age is not None else '未知'
    if status in ('COMPLETE', 'PAUSED', 'FAILED', 'BUDGET_EXHAUSTED'):
        heartbeat += '（终态，无需持续心跳）'
    elif age is not None and age > 30:
        heartbeat += '（偏旧，核实进程；不自动重启）'
    lines = ['=' * width, data.get('title', 'CubePlace'), '=' * width,
             f'状态：{status_label}    阶段完成：{completed}/{total}  [{bar}] {fraction*100:.0f}%',
             f'活动时间：{duration(used)} / {duration(cap)}    心跳：{heartbeat}',
             f'预计剩余：{eta_text}    剩余活动预算：{duration(remaining)}',
             f'当前单元：{p.get("unit", "收尾 / 等待" if status == "COMPLETE" else "未知")}  '
             f'当前步：{child.get("episode_step", "--")}/{child.get("episode_limit", "--")}',
             f'磁盘空闲：{data.get("disk_free_bytes",0)/1024**3:.2f} GiB   ' + ('（启动5 GiB / 运行256 MiB）' if data.get('kind') in ('cubeplace_horizon', 'cubeplace_placement') else ''),
             resource,
             '-' * width,
             cell('阶段 / 模型', 36 if width >= 92 else 26) + cell('状态', 14) + cell('完成', 10) + cell('成功', 6) + '时间' if width >= 72 else '阶段 / 状态 / 完成 / 成功 / 时间',
             '-' * width]
    for row in rows:
        q = row.get('progress') or {}
        label = LABELS.get(q.get('status', 'NOT_STARTED'), q.get('status'))
        done, count = q.get('done', 0), q.get('total', row.get('total', 0))
        if width >= 72:
            lines.append(cell(row['label'], 36 if width >= 92 else 26) + cell(label, 14) + cell(f'{done}/{count}', 10)
                         + cell(q.get('successes', '--'), 6) + duration(q.get('elapsed_seconds')))
        else:
            lines += [row['label'], f'  {label} | {done}/{count} | 成功{q.get("successes", "--")} | {duration(q.get("elapsed_seconds"))}']
    error = state.get('error') or p.get('error') or child.get('error')
    lines += ['-' * width]
    if error:
        lines += ['最近错误：' + str(error)[:width*2]]
    if child.get('pause_reason') or p.get('pause_reason'):
        lines += ['暂停原因：' + str(child.get('pause_reason') or p['pause_reason'])]
    lines += ['Operation：' + data['operation'], '日志：' + data['log'],
              'Q 关闭观察 | F/R/P/方向键不执行控制 | 暂停/恢复请用对应BAT', '=' * width]
    wrapped = []
    for line in lines:
        # Wrap by terminal cells, including Chinese characters and long absolute paths.
        while sum(2 if unicodedata.east_asian_width(c) in ('F', 'W') else 1 for c in line) > width:
            part = cell(line, width).rstrip()
            if not part:
                part = line[:width]
            wrapped.append(part)
            line = line[len(part):]
        wrapped.append(line)
    return '\n'.join(wrapped)


def observe_key(reader):
    key = reader()
    if key in ('\x00', '\xe0'):
        reader()
        return False
    return key.lower() == 'q'


def monitor(operation, *, once=False, json_output=False):
    while True:
        data = snapshot(operation)
        if not once and not json_output and os.name == 'nt':
            os.system('cls')
        print(json.dumps(data, ensure_ascii=False, indent=2) if json_output else render(data, shutil.get_terminal_size((112, 38)).columns), flush=True)
        if once:
            return
        import msvcrt
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            if msvcrt.kbhit():
                if observe_key(msvcrt.getwch):
                    return
            time.sleep(.05)


def main():
    parser = argparse.ArgumentParser(description='Read-only CubePlace monitor; Q closes observation only')
    parser.add_argument('--operation', required=True)
    parser.add_argument('--once', action='store_true')
    parser.add_argument('--json', action='store_true')
    args = parser.parse_args()
    monitor(args.operation, once=args.once, json_output=args.json)


if __name__ == '__main__':
    main()
