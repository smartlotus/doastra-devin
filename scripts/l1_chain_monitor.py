"""L1 三阶段链只读监控 TUI（S1 -> S2 -> S3）。

观察与控制分离：本窗口不发车、不暂停、不停止任何任务，关闭它也不影响运行。
[↑/↓] 只切换阶段清单的选中行，[空格] 只切换详略，[Q] 只退出本窗口。
画面全部来自盘上真实收据：训练/评测心跳、gate、台账、进程与资源，每次刷新重新读取。
渲染为纯函数 render_text(snapshot, width, height)，可被 tests/chain/test_chain_tui.py 直接检验。
样式复用项目既有 TUI 的裁剪/宽度/时长工具（src/spatial/tui.py，本运行期内只读引用）。
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _key, _value in {'HF_HOME': '.runtime/cache/hf', 'HF_HUB_CACHE': '.runtime/cache/hf/hub',
                     'HF_DATASETS_CACHE': '.runtime/cache/datasets',
                     'TORCH_HOME': '.runtime/cache/torch',
                     'TORCH_EXTENSIONS_DIR': '.runtime/torch_extensions',
                     'XDG_CACHE_HOME': '.runtime/cache', 'TEMP': '.runtime/tmp',
                     'TMP': '.runtime/tmp', 'TMPDIR': '.runtime/tmp',
                     'MPLCONFIGDIR': '.runtime/matplotlib', 'CUDA_CACHE_PATH': '.runtime/cuda',
                     'NUMBA_CACHE_DIR': '.runtime/numba', 'HF_HUB_OFFLINE': '1',
                     'HF_DATASETS_OFFLINE': '1', 'CUBLAS_WORKSPACE_CONFIG': ':4096:8',
                     'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONNOUSERSITE': '1',
                     'PYTHONUTF8': '1'}.items():
    os.environ[_key] = _value if _value in ('1', ':4096:8') else str(ROOT / _value)

sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT))

CHAIN_DIR = ROOT / 'reports' / 'l1_s1_s2_s3_chain_20261001'
STEPS_PATH = CHAIN_DIR / 'CHAIN_STEPS.json'
S2_DECISION = (ROOT / 'extensions' / 'manipulation_lab' / 'reports'
               / 'c_base_competence_v2_20261001' / 'S2_DECISION.json')
#: The chain hands off on these paths, so the screen must read the same ones - a decision file the
#: monitor looks for in a directory nobody writes to is indistinguishable from a stage that never ran.
S3_DECISION = ROOT / 'reports' / 'l1_m00_admission_20261001' / 'S3_DECISION.json'
S3_ADMISSION = ROOT / 'reports' / 'l1_m00_admission_20261001' / 'M01_ADMISSION.json'
TAGS = ('replication_v2_operations', 'replication_v2_watch', 'replication_v2_train',
        'replication_v2_eval', 'chain_s1_s2_s3', 'competence', 'method_pilot')
STATE_CN = {'RUNNING': '运行中', 'MODEL SAVED': '模型已存', 'NOT STARTED': '未开始',
            'GATE PASS': '门通过', 'GATE FAIL': '门未通过', 'PAUSED': '已暂停',
            'INCOMPLETE': '未完成', 'TECHNICALLY_INADMISSIBLE': '技术不合格'}
BAR = '█'
BAR_EMPTY = '░'


def read_json(path):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8-sig'))
    except Exception:                                        # noqa: BLE001
        return None


def duration(seconds):
    if seconds is None:
        return '--:--:--'
    seconds = max(0, int(seconds or 0))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f'{h:02d}:{m:02d}:{s:02d}'


def bar(fraction, width):
    fraction = max(0.0, min(1.0, fraction))
    filled = int(round(fraction * width))
    return BAR * filled + BAR_EMPTY * (width - filled)


def clip(text, width):
    text = str(text)
    out, used = '', 0
    for ch in text:
        n = 2 if ord(ch) > 0x2E7F else 1
        if used + n > width:
            return out + ('…' if used + 1 <= width else '')
        out += ch
        used += n
    return out


def pad(text, width):
    text = clip(text, width)
    used = sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)
    return text + ' ' * max(0, width - used)


def gpu_line():
    try:
        out = subprocess.run(['nvidia-smi',
                              '--query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu',
                              '--format=csv,noheader,nounits'], capture_output=True, text=True,
                             timeout=20)
        used, total, util, temp = [p.strip() for p in out.stdout.strip().splitlines()[0].split(',')]
        return {'memory': f'{used}/{total} MiB', 'util': int(util), 'temp': int(temp)}
    except Exception:                                        # noqa: BLE001
        return {'memory': '不可读', 'util': None, 'temp': None}


def power_line():
    try:
        out = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             "Get-CimInstance Win32_Battery | ForEach-Object { '{0}|{1}' -f $_.BatteryStatus, "
             '$_.EstimatedChargeRemaining }'], capture_output=True, text=True, timeout=30)
        status, _, charge = (out.stdout or '').strip().partition('|')
        if not status:
            return '电源：无电池信息'
        mode = {'1': '电池供电', '2': '外接电源'}.get(status.strip(), f'状态{status.strip()}')
        return f'电源：{mode} {charge.strip().split(".")[0]}%'
    except Exception:                                        # noqa: BLE001
        return '电源：不可读'


def alive_processes():
    try:
        out = subprocess.run(
            ['powershell', '-NoProfile', '-Command',
             "Get-CimInstance Win32_Process | Where-Object { $_.Name -eq 'python.exe' } | "
             "ForEach-Object { '{0}|{1}' -f $_.ProcessId, $_.CommandLine }"],
            capture_output=True, text=True, timeout=60)
    except Exception:                                        # noqa: BLE001
        return {}
    found = {}
    for line in (out.stdout or '').splitlines():
        pid, _, command = line.partition('|')
        for tag in TAGS:
            if tag in command:
                found.setdefault(tag, []).append(pid.strip())
    return found


def s1_root():
    found = [p.parent for p in (ROOT / 'runs').glob('l1_rc0_replication_v2_*/FREEZE.json')
             if 'superseded' not in p.parent.name]
    return max(found, key=lambda p: p.stat().st_mtime) if found else None


_INTEGRITY_CACHE = {'utc': 0.0, 'value': None}


def closure_integrity(root, ttl=60.0):
    """Re-hash the frozen source closure recorded in FREEZE.json, cached for ttl seconds.

    This is the run's own protection: if any file the campaign is bound to changes on disk, the
    screen says so instead of letting a drifted identity look like a healthy run.
    """
    import hashlib
    if root is None:
        return {'files': 0, 'drift': [], 'checked': False}
    if time.time() - _INTEGRITY_CACHE['utc'] < ttl and _INTEGRITY_CACHE['value'] is not None:
        return _INTEGRITY_CACHE['value']
    recorded = ((read_json(root / 'FREEZE.json') or {}).get('config', {})
                .get('source_closure', {}).get('files') or {})
    drift = []
    for rel, want in sorted(recorded.items()):
        path = ROOT / rel
        if not path.is_file():
            drift.append(f'{rel} 已消失')
            continue
        if hashlib.sha256(path.read_bytes()).hexdigest() != want:
            drift.append(rel)
    value = {'files': len(recorded), 'drift': drift[:6], 'drift_count': len(drift),
             'checked': True, 'checked_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    _INTEGRITY_CACHE['utc'] = time.time()
    _INTEGRITY_CACHE['value'] = value
    return value


def snapshot():
    """Everything on screen, re-read from disk; absent evidence stays absent, never zero."""
    snap = {'clock': time.strftime('%H:%M:%S'), 'observed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                                                              time.gmtime())}
    snap['stop_present'] = (ROOT / 'STOP').exists()
    snap['disk_free_gib'] = round(shutil.disk_usage(ROOT).free / 1024 ** 3, 1)
    snap['gpu'] = gpu_line()
    snap['power'] = power_line()
    snap['alive'] = alive_processes()
    root = s1_root()
    snap['root'] = root.name if root else None
    snap['stages'] = []
    snap['totals'] = {'train_done': 0, 'train_total': 0, 'eval_done': 0, 'eval_total': 0}
    snap['current'] = None
    snap['ledger'] = None
    snap['eta'] = None
    snap['events'] = []
    if root:
        _s1_snapshot(root, snap)
    snap['chain'] = _chain_snapshot(snap['alive'])
    snap['integrity'] = closure_integrity(root)
    snap['s2'] = _stage_decision(S2_DECISION, 'S2 · CubePlace 名义能力 (计划书 03 §13)')
    snap['s3'] = _stage_decision(S3_DECISION, 'S3 · PushT 方法试点 (计划书 03 §14)')
    snap['s3_admission'] = read_json(S3_ADMISSION)
    snap['chain_final'] = chain_final_state()
    return snap


def _stage_decision(path, title):
    record = read_json(path) if Path(path).is_file() else None
    return {'title': title, 'present': record is not None, 'record': record}


def chain_final_state():
    """Whether the written terminal report is current truth or a leftover from an earlier stop.

    CHAIN_FINAL is produced every time a loop ends on a non-WAITING outcome, including
    ``ABORTED_STOP`` while the project root holds a pause file.  So its existence is not evidence that
    the program finished, and a reader who opens it first - as any handoff document invites - needs
    the screen to say outright that it is stale.
    """
    final_path = CHAIN_DIR / 'CHAIN_FINAL.json'
    state_path = CHAIN_DIR / 'CHAIN_STATE.json'
    final = read_json(final_path) if final_path.is_file() else None
    live = read_json(state_path).get('chain_outcome') if state_path.is_file() else None
    if final is None:
        return {'present': False, 'outcome': None, 'written_utc': None, 'chain_complete': None,
                'live_outcome': live, 'stale': False}
    outcome = final.get('chain_outcome')
    return {'present': True, 'outcome': outcome, 'written_utc': final.get('chain_outcome_utc'),
            'chain_complete': final.get('chain_complete'), 'live_outcome': live,
            'stale': outcome != live}


def _chain_snapshot(alive):
    state = read_json(CHAIN_DIR / 'CHAIN_STATE.json')
    steps = read_json(STEPS_PATH)
    order = [step['id'] for step in (steps or {}).get('steps', [])]
    entries = (state or {}).get('steps') or {}
    return {'present': state is not None, 'outcome': (state or {}).get('chain_outcome'),
            'running': bool(alive.get('chain_s1_s2_s3')),
            'steps': [{'id': step_id, 'status': entries.get(step_id, {}).get('status', '未开始'),
                       'detail': entries.get(step_id, {}).get('detail'),
                       'utc': entries.get(step_id, {}).get('recorded_utc')}
                      for step_id in order]}


def _rate(done, seconds):
    if not done or not seconds:
        return None
    return done / float(seconds)


def parse_dispatch_log(text, limit=6):
    """Readable events from a log that mixes '=== cmd ===' headers with pretty-printed JSON blocks.

    The trainer appends multi-line JSON documents back to back, so the file is scanned with
    raw_decode rather than assumed one object per line; a line that is not JSON is kept as-is
    instead of dropped, because a halt notice is exactly the thing worth seeing.
    """
    events, decoder, index = [], json.JSONDecoder(), 0
    while index < len(text):
        char = text[index]
        if char in ' \t\r\n':
            index += 1
            continue
        if char == '{':
            record = None
            try:
                record, stop = decoder.raw_decode(text, index)
            except ValueError:
                record = None
            if isinstance(record, dict):
                index = stop
                name = Path(record.get('job') or record.get('run') or '').name
                detail = record.get('detail')
                if not isinstance(detail, str):
                    detail = json.dumps(record.get('pruned') or record.get('reasons') or '',
                                        ensure_ascii=False)
                events.append(f"{str(record.get('recorded_utc') or '')[:19]} {name} "
                              f"{record.get('status', '')} {clip(detail, 55)}")
                continue
        stop = text.find('\n', index)
        stop = len(text) if stop < 0 else stop
        line = text[index:stop].strip()
        if line:
            events.append(clip(line, 110))
        index = stop + 1
    return events[-limit:]


def _s1_snapshot(root, snap):
    from research.generalization import rc0_replication_v2 as protocol
    from research.generalization import execution_control
    cfg, digest = protocol.load_frozen(root / 'FREEZE.json')
    snap['digest12'] = digest[:12]
    snap['cap_hours'] = cfg['budget']['total_active_hours_cap']
    try:
        snap['ledger'] = round(execution_control.campaign_hours(root, 1)['total_hours'], 3)
    except Exception:
        snap['ledger'] = None
    cells = protocol.evaluation_cells(cfg, digest[:12])
    conditions = []
    for cell in cells:
        if cell['arm'] == 'ABS' and cell['optimizer_seed'] == protocol.OPTIMIZER_SEEDS[0] \
                and cell['cohort'] == protocol.COHORTS[0] and cell['condition'] not in conditions:
            conditions.append(cell['condition'])
    snap['conditions'] = conditions
    train_rows, eval_rows = [], []
    per_model_seconds = []
    now = time.time()
    for job in protocol.training_jobs(cfg):
        run = ROOT / job['run']
        hb = read_json(run / 'heartbeat.json') or {}
        saved = (run / 'checkpoints' / f'step_{protocol.FINAL_STEP:06d}').is_dir()
        receipt = read_json(run / 'v2_receipt.json')
        state = 'MODEL SAVED' if saved else ('RUNNING' if hb else 'NOT STARTED')
        seconds = hb.get('elapsed')
        if saved and seconds:
            per_model_seconds.append(seconds)
        age = (now - (run / 'heartbeat.json').stat().st_mtime) if (run / 'heartbeat.json').is_file() else None
        train_rows.append({'arm': job['arm'], 'seed': job['optimizer_seed'], 'cohort': job['cohort'],
                           'state': state, 'done': hb.get('updates', 0),
                           'expected': hb.get('total_updates', protocol.FINAL_STEP),
                           'loss': hb.get('loss'), 'seconds': seconds,
                           'rate': _rate(hb.get('updates'), seconds),
                           'age': age, 'receipt': bool(receipt)})
        if state == 'MODEL SAVED':
            snap['totals']['train_done'] += 1
    snap['totals']['train_total'] = len(train_rows)
    model_index = {}
    for cell in cells:
        run = ROOT / cell['run']
        gate = read_json(run / 'gate.json')
        hb = read_json(run / 'heartbeat.json') or {}
        state = 'GATE PASS' if gate and gate.get('verdict') == 'PASS' else (
            'INCOMPLETE' if gate else ('RUNNING' if hb else 'NOT STARTED'))
        row = {'cell': cell, 'id': cell['id'], 'state': state, 'gate': gate,
               'done': hb.get('completed', 0), 'expected': hb.get('expected', cell['count']),
               'seconds': hb.get('seconds'), 'rate': _rate(hb.get('completed'), hb.get('seconds'))}
        model_index.setdefault((cell['cohort'], cell['arm'], cell['optimizer_seed']), []).append(row)
        if state == 'GATE PASS':
            snap['totals']['eval_done'] += 1
    snap['totals']['eval_total'] = len(cells)
    snap['stages'] = [{'kind': 'training', 'rows': train_rows},
                      {'kind': 'evaluation', 'models': model_index}]
    snap['model_order'] = [(job['cohort'], job['arm'], job['optimizer_seed'])
                           for job in protocol.training_jobs(cfg)]
    running_train = [row for row in train_rows if row['state'] == 'RUNNING']
    running_eval = [row for group in model_index.values() for row in group if row['state'] == 'RUNNING']
    if running_train:
        row = running_train[0]
        remaining = (row['expected'] - row['done']) / row['rate'] if row['rate'] else None
        snap['current'] = {'label': f"训练 {row['cohort']}·{row['arm']}·{row['seed']}",
                           'done': row['done'], 'expected': row['expected'], 'loss': row['loss'],
                           'rate': row['rate'], 'remaining': remaining, 'age': row['age']}
    elif running_eval:
        row = running_eval[0]
        remaining = (row['expected'] - row['done']) / row['rate'] if row['rate'] else None
        snap['current'] = {'label': f"评测 {row['id']}", 'done': row['done'],
                           'expected': row['expected'], 'loss': None, 'rate': row['rate'],
                           'remaining': remaining, 'age': None}
    else:
        snap['current'] = None
    pending_train = snap['totals']['train_total'] - snap['totals']['train_done']
    pending_eval = snap['totals']['eval_total'] - snap['totals']['eval_done']
    measured_model = max(per_model_seconds) if per_model_seconds else None
    per_cell = cfg['budget'].get('cost_basis', {}).get('evaluation_seconds_per_cell', {})
    completed_cells = []
    for group in model_index.values():
        for row in group:
            if row['state'] != 'GATE PASS':
                continue
            elapsed = read_json(ROOT / row['cell']['run'] / 'elapsed.json') or {}
            seconds = elapsed.get('seconds') or row['seconds']
            if seconds:
                completed_cells.append(float(seconds))
    cell_basis = max(completed_cells) if completed_cells else per_cell.get('max')
    snap['eta'] = {
        'models_left': pending_train, 'cells_left': pending_eval,
        'model_seconds_basis': measured_model,
        'cell_seconds_basis': cell_basis,
        'cell_basis_label': (f'本轮实测 {len(completed_cells)} 格' if completed_cells
                             else '历史收据口径'),
        'hours': None, 'unknown': []}
    if measured_model and cell_basis:
        seconds = pending_train * measured_model + pending_eval * cell_basis
        snap['eta']['hours'] = round(seconds / 3600.0, 2)
    else:
        snap['eta']['unknown'].append('训练或评测单格秒数缺实测，不给虚假 ETA')
    analysis = read_json(root / 'ANALYSIS.json')
    snap['analysis'] = analysis
    events = []
    log_path = root / 'dispatch_log.txt'
    if log_path.is_file():
        events = parse_dispatch_log(log_path.read_text(encoding='utf-8', errors='replace'))
    watch = root / 'watch.log'
    if watch.is_file():
        events += watch.read_text(encoding='utf-8', errors='replace').splitlines()[-2:]
    snap['events'] = events[-6:]


def render_text(snap, width=112, height=40, selected=0, verbose=False):
    w = max(60, width - 1)
    lines = []
    headline = 'L1 三阶段链监控 · S1 PushT 复验 → S2 CubePlace 能力 → S3 方法试点'
    verdict = (snap.get('analysis') or {}).get('verdict')
    top_state = ('已终态：' + verdict) if verdict else (
        '运行中' if snap.get('alive', {}).get('replication_v2_train')
        or snap.get('alive', {}).get('replication_v2_eval') else '空闲/未发车')
    lines.append(pad(headline, w)[:w])
    lines.append(f"时钟 {snap['clock']}   状态: {top_state}   run: {snap.get('root') or '未发现'}"
                 f"   digest {snap.get('digest12') or '-'}")
    stop = snap['stop_present']
    active = bool(snap.get('current'))
    if stop and active:
        pause_text = '已请求暂停：运行中的作业会停在最近一个安全边界（请求中，尚未落停）'
    elif stop:
        pause_text = '已暂停：没有活跃作业，恢复请删 STOP 后用 Launch_L1_Chain.bat'
    else:
        pause_text = '未请求暂停（Pause_L1_Chain.bat 写入项目根 STOP 即请求暂停）'
    lines.append(f"暂停: {pause_text}")
    integrity = snap.get('integrity') or {}
    if integrity.get('checked'):
        lines.append(f"冻结闭包: {integrity['files'] - integrity['drift_count']}/{integrity['files']} "
                     f"逐字节一致" + ('（漂移：' + ', '.join(integrity['drift']) + '）'
                                  if integrity['drift_count'] else ''))
    lines.append(f"资源: GPU {snap['gpu']['memory']} {snap['gpu']['util']}% "
                 f"{snap['gpu']['temp'] or '--'}°C   磁盘剩余 {snap['disk_free_gib']} GiB   "
                 f"{snap['power']}")
    short = {'replication_v2_operations': 'S1调度', 'replication_v2_watch': 'S1监控',
             'replication_v2_train': 'S1训练', 'replication_v2_eval': 'S1评测',
             'chain_s1_s2_s3': '链监督', 'competence': 'S2', 'method_pilot': 'S3工具'}
    lines.append('进程: ' + (', '.join(f'{short.get(tag, tag)} pid {",".join(pids)}'
                                       for tag, pids in sorted(snap['alive'].items()))
                             or '无链上进程'))
    totals = snap['totals']
    done = totals['train_done'] + totals['eval_done']
    expected = totals['train_total'] + totals['eval_total']
    if expected:
        lines.append(f"总进度 [{bar(done / expected, 34)}] {done}/{expected} "
                     f"训练 {totals['train_done']}/{totals['train_total']} · "
                     f"评测 {totals['eval_done']}/{totals['eval_total']}")
    cap = snap.get('cap_hours')
    if snap.get('ledger') is not None and cap:
        lines.append(f"预算   [{bar(snap['ledger'] / cap, 34)}] {snap['ledger']:.2f} h / {cap} h "
                     f"剩余 {cap - snap['ledger']:.2f} h")
    cur = snap['current']
    if cur:
        lines.append(f"当前   {cur['label']}  {cur['done']}/{cur['expected']}"
                     + (f"  loss {cur['loss']:.4f}" if isinstance(cur['loss'], float) else '')
                     + (f"  {cur['rate']:.2f}/s" if cur['rate'] else '')
                     + (f"  本作业剩余 {duration(cur['remaining'])}" if cur['remaining'] else
                        '  剩余无法估计'))
        if cur.get('age') is not None:
            lines[-1] += f"  心跳 {cur['age']:.0f}s 前" + ('（偏旧，勿直接判死）' if cur['age'] > 90 else '')
    eta = snap['eta']
    if eta:
        base = (f"预计   剩余 {eta['hours']} h（{eta['models_left']} 模型 × "
                f"{duration(eta['model_seconds_basis'])} + {eta['cells_left']} 格 × "
                f"{duration(eta['cell_seconds_basis'])}）") if eta['hours'] else \
               '预计   无法给出（成本输入缺实测）'
        lines.append(base + f"（评测口径：{eta['cell_basis_label']}）"
                     + ('；' + '；'.join(eta['unknown']) if eta['unknown'] else ''))
    lines.append('─' * min(w, 108))
    stage_lines = _render_stages(snap, w, selected, verbose)
    lines += stage_lines
    lines.append('─' * min(w, 108))
    chain = snap['chain']
    lines.append(f"链监督: {'运行中' if chain['running'] else '未运行'} · "
                 f"最近结果 {chain['outcome'] or '无'}")
    for step in chain['steps']:
        lines.append(f"   {pad(step['id'], 30)} {pad(step['status'], 28)} "
                     f"{clip(str(step['utc'] or '').replace('T', ' ')[:19], 20)}")
    for key in ('s2', 's3'):
        stage = snap[key]
        lines.append(pad(stage['title'], 60) +
                     (f"判定 {clip(json.dumps(stage['record'].get('verdict', {}), ensure_ascii=False), 30)}"
                      if stage['present'] else '判定 未写入（该阶段尚未终态）'))
    admission = snap.get('s3_admission')
    if admission:
        lines.append(f"S3 准入: {admission.get('verdict')}，阻塞 {len(admission.get('blockers') or [])} 项"
                     + (f"（首条：{clip(admission['blockers'][0], 78)}）" if admission.get('blockers') else ''))
    final = snap.get('chain_final')
    if final is not None:
        if final['present']:
            lines.append(f"终局报告: {final['outcome']} @ {str(final['written_utc'] or '')[:19]}"
                         + (f"  ← 陈旧，链当前为 {final['live_outcome']}，此文件不代表已收尾"
                            if final['stale'] else '  ← 与当前状态一致'))
        else:
            lines.append('终局报告: 未写入（链还没走到终态）')
    if snap['events']:
        lines.append('最近事件:')
        lines += [f'   {clip(event, w - 4)}' for event in snap['events'][-3:]]
    lines.append('─' * min(w, 108))
    lines.append('只读窗口：[↑/↓] 翻页   [空格] 详略   [Q] 退出（不会停止任何任务）；'
                 '暂停请用 Pause_L1_Chain.bat')
    return '\n'.join(clip(line, w) for line in lines)


def _render_stages(snap, width, selected, verbose):
    lines = []
    stages = snap['stages']
    if not stages:
        return ['阶段清单：S1 尚未冻结或收据缺失']
    training = next((s for s in stages if s['kind'] == 'training'), None)
    evaluation = next((s for s in stages if s['kind'] == 'evaluation'), None)
    marks = {'MODEL SAVED': '✔', 'GATE PASS': '✔', 'RUNNING': '▶', 'NOT STARTED': '·',
             'INCOMPLETE': '✖'}
    if training:
        lines.append(f"训练（{snap['totals']['train_done']}/{snap['totals']['train_total']} 完成，"
                     f"终点 step_005000）")
        columns = 2 if width > 90 else 1
        rows = training['rows']
        for start in range(0, len(rows), columns):
            cells = []
            for row in rows[start:start + columns]:
                text = (f"{pad(row['cohort'].replace('queue_', 'q'), 4)}{pad(row['arm'], 7)}"
                        f"{row['seed']} {marks.get(row['state'], '?')} "
                        f"{row['done']}/{row['expected']} {duration(row['seconds'])}")
                if verbose and row['rate']:
                    text += f" {row['rate']:.1f}u/s"
                cells.append(pad(text, int(width / columns) - 1))
            lines.append('  ' + ''.join(cells))
    if evaluation:
        totals = snap['totals']
        lines.append(f"评测（{totals['eval_done']}/{totals['eval_total']} 格门通过；"
                     f"每格 50 次 reset，列＝条件）")
        header = '  ' + pad('模型', 22) + ''.join(pad(c.replace('joint_', '').replace('_m', '−')
                                                .replace('_p', '+').replace('020', '2cm'), 13)
                                                for c in snap.get('conditions', []))
        lines.append(header)
        models = evaluation['models']
        order = snap.get('model_order') or sorted(models)
        for index, key in enumerate(order):
            group = models.get(key) or []
            marker = '▶' if index == selected % max(1, len(order)) else ' '
            label = f"{key[0].replace('queue_', 'q')}·{key[1]}·{key[2]}"
            row = f"{marker}{pad(label, 21)}"
            by_condition = {item['cell']['condition']: item for item in group}
            for condition in snap.get('conditions', []):
                item = by_condition.get(condition)
                if not item:
                    row += pad('—', 13)
                    continue
                if item['state'] == 'GATE PASS':
                    row += pad('✔ ' + str((item['gate'] or {}).get('successes')), 13)
                elif item['state'] == 'RUNNING':
                    row += pad(f"▶ {item['done']}/{item['expected']}", 13)
                elif item['state'] == 'INCOMPLETE':
                    row += pad('✖ ' + str((item['gate'] or {}).get('verdict')), 13)
                else:
                    row += pad('·', 13)
            lines.append('  ' + clip(row, width))
    return lines


def emit(text):
    """打印，但不因为被重定向就崩。

    交互窗口走控制台 Unicode API，中文本来就好；被管道/文件接管时 Python 改用本机码表
    （这台机 cp936），有些字形编不出来。屏幕是产品，所以让输出降级而不是让程序死掉——
    同时故意不改控制台编码：把 UTF-8 字节硬灌进窗口只会让你看到满屏乱码。
    """
    try:
        print(text, flush=True)
    except UnicodeEncodeError:
        encoding = getattr(sys.stdout, 'encoding', None) or 'ascii'
        sys.stdout.buffer.write(text.encode(encoding, errors='replace') + b'\n')
        sys.stdout.buffer.flush()


def json_payload():
    """A flat, explicitly-serialisable readout for scripts and audits.

    The internal snapshot is built for the screen and carries tuple-keyed model groupings, which
    `json.dumps` refuses regardless of `default=`; dumping it whole made --json exit non-zero with an
    empty document, which is the worst possible behaviour for a tool someone reaches for at 3am.
    """
    root = s1_root()
    payload = {'observed_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
               'gpu': gpu_line(), 'power': power_line(),
               'stop_present': (ROOT / 'STOP').exists(),
               'free_disk_gib': round(shutil.disk_usage(ROOT).free / 1024 ** 3, 1),
               'alive': alive_processes(), 's1_root': root.name if root else None,
               'chain_state': read_json(CHAIN_DIR / 'CHAIN_STATE.json'),
               'chain_final': chain_final_state(),
               's2_decision': read_json(S2_DECISION), 's3_decision': read_json(S3_DECISION),
               's3_admission': read_json(S3_ADMISSION)}
    if root:
        from research.generalization import execution_control
        gates = sorted(root.glob('eval_*/gate.json'))
        payload['s1_gates'] = len(gates)
        payload['s1_analysis_present'] = (root / 'ANALYSIS.json').is_file()
        payload['s1_ledger_hours'] = round(
            execution_control.campaign_hours(root, 1)['total_hours'], 4)
        payload['s1_cap_hours'] = ((read_json(root / 'FREEZE.json') or {}).get('config', {})
                                   .get('budget', {}).get('total_active_hours_cap'))
        payload['s1_jobs'] = [{'job': train.name,
                               'updates': (read_json(train / 'heartbeat.json') or {}).get('updates'),
                               'model_saved': (train / 'checkpoints'
                                               / 'step_005000').is_dir()}
                              for train in sorted(root.glob('train_*'))]
        integrity = closure_integrity(root)
        payload['s1_closure_files'] = integrity.get('files')
        payload['s1_closure_drift'] = integrity.get('drift_count')
    return payload


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once', action='store_true', help='打印一帧后退出（脚本/测试用）')
    parser.add_argument('--json', action='store_true', help='输出快照的机器可读形式')
    parser.add_argument('--interval', type=float, default=2.0)
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args(argv)
    if args.json:
        emit(json.dumps(json_payload(), indent=2, sort_keys=True, default=str, ensure_ascii=True))
        return 0
    if args.once:
        emit(render_text(snapshot(), verbose=args.verbose))
        return 0
    from spatial.tui import _enable_terminal, _key
    _enable_terminal()
    selected, verbose = 0, args.verbose
    sys.stdout.write('\x1b[?1049h\x1b[?25l')
    try:
        last = 0.0
        while True:
            key = _key()
            if key in ('q', '\x03'):
                break
            if key == 'up':
                selected -= 1
            elif key == 'down':
                selected += 1
            elif key == ' ':
                verbose = not verbose
            if time.monotonic() - last >= args.interval:
                size = shutil.get_terminal_size((112, 42))
                text = render_text(snapshot(), size.columns, size.lines, selected, verbose)
                coloured = []
                for index, line in enumerate(text.splitlines()):
                    style = '\x1b[1;36m' if index == 0 else '\x1b[0m'
                    if line.startswith('暂停') and '未请求' not in line:
                        style = '\x1b[1;33m'
                    if line.startswith('只读窗口'):
                        style = '\x1b[2m'
                    coloured.append(style + line)
                sys.stdout.write('\x1b[H' + '\n'.join(coloured) + '\x1b[0m\x1b[J')
                sys.stdout.flush()
                last = time.monotonic()
            time.sleep(0.05)
    finally:
        sys.stdout.write('\x1b[?1049l\x1b[?25h')
        sys.stdout.flush()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
