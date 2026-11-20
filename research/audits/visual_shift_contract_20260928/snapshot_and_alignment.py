"""Stage01 (L1-A00-P) snapshot + source-alignment collector.

CPU-only, read-only over every audited artifact. It writes only into the dated report directory
given on the command line and performs no import of a launcher, no CUDA initialisation, no model
forward, and no process control.
"""
from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else None
if OUT is None:
    raise SystemExit('usage: snapshot_and_alignment.py <report-dir>')
if OUT.exists() and any(OUT.iterdir()):
    raise SystemExit(f'refusing to overwrite a non-empty report dir: {OUT}')
OUT.mkdir(parents=True, exist_ok=True)

RUN = ROOT / 'runs/l1_visual_shift_bba838ac665e'
BUNDLE = ROOT / 'runs/student_campaign_20260910_095428_89133ce2/prepare/bundle.json'
CONFIG_V1 = ROOT / 'configs/generalization/l1_visual_shift_v1.json'
CONFIG_V2 = ROOT / 'configs/generalization/l1_visual_shift_v2.json'
N9_AUDIT = ROOT / 'runs/n9_spatial_response_5703c375964a/TRAINING_SUPPORT_AUDIT.json'

# Files whose bytes the audit must bind, independent of any report that describes them.
AUDITED_SOURCES = [
    'src/spatial/student_data.py',
    'src/spatial/student_train.py',
    'src/spatial/backend.py',
    'src/spatial/workflow.py',
    'src/spatial/core.py',
    'src/spatial/runtime.py',
    'src/spatial/student_eval.py',
    'research/generalization/visual_shift.py',
    'research/generalization/visual_shift_training.py',
    'research/generalization/visual_shift_pilot.py',
    'research/generalization/visual_shift_v2.py',
    'research/generalization/visual_shift_analysis.py',
    'scripts/l1_visual_shift_train.py',
    'scripts/l1_visual_shift_eval.py',
    'scripts/l1_visual_shift_eval_all.py',
    'scripts/l1_visual_shift_v2_train.py',
    'scripts/l1_visual_shift_v2_eval.py',
    'configs/generalization/l1_visual_shift_v1.json',
    'configs/generalization/l1_visual_shift_v2.json',
    'plans/20260928_v02_staged/00_START_HERE.md',
    'plans/20260928_v02_staged/01_PUSHT_CONTRACT_AUDIT.md',
]

# lerobot 0.4.4 as actually installed in the designated read-only environment.
SITE = Path('C:/Users/28389/Desktop/lerobot/so101-workspace/envs/so101/lib/site-packages/lerobot')
LEROBOT_SOURCES = [
    'policies/factory.py',
    'policies/act/modeling_act.py',
    'policies/act/processor_act.py',
    'policies/act/configuration_act.py',
    'policies/pretrained.py',
    'processor/normalize_processor.py',
    'processor/pipeline.py',
]


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def git(*args):
    return subprocess.run(['git', *args], cwd=str(ROOT), capture_output=True, text=True,
                          encoding='utf-8', errors='replace').stdout.strip()


def processes():
    """OS evidence for what is really running; a top-level FAILED record is not evidence.

    PowerShell emits CreationDate as `/Date(<ms epoch>)/`, so convert it rather than trusting the
    rendering. A recorded supervisor PID may already belong to an unrelated process.
    """
    script = ("Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" "
              '| Select-Object ProcessId,CreationDate,CommandLine | ConvertTo-Json -Compress')
    raw = subprocess.run(['powershell', '-NoProfile', '-Command', script],
                         capture_output=True, text=True, encoding='utf-8',
                         errors='replace').stdout.strip()
    if not raw:
        raise RuntimeError('the OS process query returned nothing; liveness cannot be recorded')
    single = json.loads(raw)
    emitted = single if isinstance(single, list) else [single]
    rows = []
    for entry in emitted:
        created = entry.get('CreationDate') or ''
        digits = ''.join(char for char in created if char.isdigit())
        created_utc = (dt.datetime.fromtimestamp(int(digits) / 1000, dt.timezone.utc).isoformat()
                       if digits else created)
        command = ' '.join((entry.get('CommandLine') or '').split())
        if command:
            rows.append({'pid': entry['ProcessId'], 'created_utc': created_utc,
                         'command_line': command})
    return sorted(rows, key=lambda row: row['pid'])


now = dt.datetime.now(dt.timezone.utc)
stamp = now.strftime('%Y%m%dT%H%M%SZ')

state = read_json(RUN / 'state.json')
procs = processes()
by_pid = {row['pid']: row for row in procs}
# The supervisor identity a run recorded may outlive the process it named (Windows reuses PIDs).
recorded_supervisor = state.get('supervisor') or {}
sup = by_pid.get(recorded_supervisor.get('pid'))
identity_checks = [{
    'recorded_pid': recorded_supervisor.get('pid'),
    'recorded_created': recorded_supervisor.get('created'),
    'pid_present_now': sup is not None,
    'command_line_now': sup['command_line'] if sup else None,
    'belongs_to_this_run_now': bool(sup) and 'l1_visual_shift' in sup['command_line'],
    'verdict': ('PID REUSED BY AN UNRELATED PROCESS' if sup and not sup['command_line']
                .count('l1_visual_shift') else
                ('MATCH' if sup else 'NOT RUNNING')),
}]
eval_runner = read_json(RUN / 'eval_runner.json')
runner = by_pid.get(eval_runner.get('pid'))
identity_checks.append({
    'recorded_pid': eval_runner.get('pid'),
    'source': 'eval_runner.json',
    'pid_present_now': runner is not None,
    'command_line_now': runner['command_line'] if runner else None,
    'verdict': 'RUNNER ALIVE' if runner and 'l1_visual_shift_eval_all' in runner['command_line']
               else 'RUNNER NOT CONFIRMED ALIVE',
})
live_eval_children = [row for row in procs
                      if 'l1_visual_shift_eval.py' in row['command_line']]

snapshot = {
    'schema': 'l1-contract-audit-snapshot-v1',
    'task_id': 'L1-A00-P',
    'taken_utc': now.isoformat(),
    'git': {
        'head': git('rev-parse', 'HEAD'),
        'branch': git('rev-parse', '--abbrev-ref', 'HEAD'),
        'status_porcelain_lines': len([l for l in git('status', '--porcelain').splitlines() if l]),
        'tracked_modifications': [l for l in git('status', '--porcelain').splitlines()
                                  if l.startswith(' M') or l.startswith('M ')],
    },
    'run_directory': str(RUN.relative_to(ROOT)),
    'run_state_json': state,
    'freeze': read_json(RUN / 'FREEZE.json'),
    'eval_runner': eval_runner,
    'active_python_processes': procs,
    'recorded_identity_checks': identity_checks,
    'live_evaluation_child_processes': live_eval_children,
    'note': 'run state.json status and eval_runner.json status are reproduced verbatim; '
           'liveness is concluded only from the process list in this same record',
}
(OUT / 'SNAPSHOT.json').write_text(json.dumps(snapshot, indent=2) + '\n', encoding='utf-8')

input_hashes = {
    'schema': 'l1-contract-audit-input-hashes-v1',
    'computed_utc': now.isoformat(),
    'project_sources': {},
    'lerobot_installed_sources': {},
    'other_inputs': {},
    'environment': {},
}
for name in AUDITED_SOURCES:
    path = ROOT / name
    input_hashes['project_sources'][name] = (
        {'sha256': sha256(path), 'bytes': path.stat().st_size}
        if path.is_file() else {'present': False})
for name in LEROBOT_SOURCES:
    path = SITE / name
    input_hashes['lerobot_installed_sources'][name] = (
        {'sha256': sha256(path), 'bytes': path.stat().st_size}
        if path.is_file() else {'present': False})
for label, path in (('bundle', BUNDLE), ('n9_training_support_audit', N9_AUDIT),
                    ('training_jobs_manifest', RUN / 'manifests/TRAINING_JOBS.json'),
                    ('evaluation_cells_manifest', RUN / 'manifests/EVALUATION_CELLS.json')):
    input_hashes['other_inputs'][label] = {'path': str(path), 'sha256': sha256(path)}
import numpy  # noqa: E402
input_hashes['environment'] = {
    'python': sys.version.split()[0],
    'executable': sys.executable,
    'numpy': numpy.__version__,
    'platform': sys.platform,
}
(OUT / 'INPUT_HASHES.json').write_text(json.dumps(input_hashes, indent=2) + '\n', encoding='utf-8')

# --- SOURCE_ALIGNMENT.csv -------------------------------------------------------------------------
# For each of the six training jobs: does the source recorded in its manifest still exist, does the
# current file match that recorded hash, and where do the final / validation-best checkpoints point.
OS_SEP = '\\'
current = {name.replace('/', OS_SEP): sha256(ROOT / name)
           for name in AUDITED_SOURCES if (ROOT / name).is_file()}
jobs = read_json(RUN / 'manifests/TRAINING_JOBS.json')
rows = []
for job in jobs:
    run = ROOT / job['run']
    manifest = read_json(run / 'manifest.json')
    terminal = read_json(run / 'terminal.json')
    receipt = read_json(run / 'visual_shift_receipt.json')
    code = manifest['code']
    trainer_hash_recorded = code.get('src\\spatial\\student_train.py')
    data_hash_recorded = code.get('src\\spatial\\student_data.py')
    final_dir = Path(terminal['last_checkpoint'])
    best_dir = Path(terminal['checkpoint'])
    checkpoint_receipt = read_json(final_dir / 'checkpoint.json')
    rows.append({
        'model_id': job['id'],
        'arm': job['arm'],
        'optimizer_seed': job['optimizer_seed'],
        'run': job['run'],
        'updates_recorded': terminal['updates'],
        'updates_expected': job['updates'],
        'receipt_updates': receipt['trainer_result']['updates'],
        'trainer_hash_recorded': trainer_hash_recorded,
        'trainer_hash_present_on_disk': current.get('src\\spatial\\student_train.py'),
        'trainer_hash_match': 'MATCH' if trainer_hash_recorded == current.get(
            'src\\spatial\\student_train.py') else 'DIFFER_OR_ABSENT',
        'data_hash_recorded': data_hash_recorded,
        'data_hash_present_on_disk': current.get('src\\spatial\\student_data.py'),
        'data_hash_match': 'MATCH' if data_hash_recorded == current.get(
            'src\\spatial\\student_data.py') else 'DIFFER_OR_ABSENT',
        'bundle_hash_recorded': manifest['bundle_hash'],
        'bundle_hash_recomputed': sha256(BUNDLE),
        'bundle_hash_match': 'MATCH' if manifest['bundle_hash'] == sha256(BUNDLE) else 'DIFFER',
        'n_training_ids': len(manifest['ids']),
        'validation_ids_count': len(manifest['validation_ids']),
        'template_config_hash_recorded': manifest['template_config_hash'],
        'final_checkpoint': str(final_dir.relative_to(ROOT)),
        'final_checkpoint_exists': final_dir.is_dir(),
        'final_checkpoint_step': checkpoint_receipt['step'],
        'final_checkpoint_files': ';'.join(sorted(checkpoint_receipt['files'])),
        'final_model_safetensors_sha': checkpoint_receipt['files'].get('model.safetensors'),
        'final_model_bytes': (final_dir / 'model.safetensors').stat().st_size,
        'validation_best_checkpoint': str(best_dir.relative_to(ROOT)),
        'validation_best_step': int(best_dir.name.replace('step_', '')),
        'validation_l1_reported': terminal['validation_l1'],
        'identity_hash': terminal['identity_hash'],
        'augmentation_in_receipt': json.dumps(receipt['augmentation']),
        'scientific_checkpoint_rule': receipt['scientific_checkpoint'],
    })
fields = list(rows[0])
with (OUT / 'SOURCE_ALIGNMENT.csv').open('w', newline='', encoding='utf-8-sig') as handle:
    writer = csv.DictWriter(handle, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)

# --- validation_l1 trend per model -----------------------------------------------------------------
trend = {'schema': 'l1-contract-audit-validation-trend-v1', 'models': {}}
for job in jobs:
    run = ROOT / job['run']
    entry = {}
    for path in sorted((run / 'checkpoints').glob('step_*/checkpoint.json')):
        receipt = read_json(path)
        entry[path.parent.name] = {'validation_l1': receipt.get('validation_l1'),
                                   'elapsed': receipt.get('elapsed'),
                                   'identity_hash': receipt.get('identity_hash')}
    trend['models'][f"{job['arm']}/seed{job['optimizer_seed']}"] = entry
(OUT / 'VALIDATION_TREND.json').write_text(json.dumps(trend, indent=2) + '\n', encoding='utf-8')

print(json.dumps({'report_dir': str(OUT), 'stamp': stamp,
                  'models': len(rows),
                  'trainer_hash_matches': sum(1 for r in rows
                                              if r['trainer_hash_match'] == 'MATCH'),
                  'processes_captured': len(snapshot['active_python_processes'])}, indent=2))
