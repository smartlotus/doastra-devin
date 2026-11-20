"""Copy existing failed-run evidence into one bounded cloud archive."""
import hashlib
import json
from pathlib import Path
import shutil
import signal
import time

from a02_cloud_native import digest, write_json
from a02_interface_cloud import archive_evidence, compact

RESULT = 'AB_A_EVIDENCE_RESULT.json'
RECEIPT = 'AB_A_EVIDENCE_ARCHIVE_RECEIPT.json'
LOGS = ('NATIVE_PHASE1_STDOUT.txt', 'NATIVE_PHASE1_STDERR.txt', 'NATIVE_PHASE1_RETURN.json')
CAP = 128 * 1024**2


def proof(path):
    return dict(bytes=path.stat().st_size, sha256=digest(path))


def unique(root, name, directory=False):
    matches = [p for p in root.rglob(name) if (p.is_dir() if directory else p.is_file())]
    if len(matches) != 1 or matches[0].is_symlink():
        raise ValueError(f'Expected one mounted {name}')
    return matches[0]


def copy_file(source, destination, manifest):
    if source.is_symlink() or not source.is_file():
        raise ValueError('Only regular evidence files may be copied')
    pin = proof(source)
    if len(manifest) >= 120 or sum(row['bytes'] for row in manifest) + pin['bytes'] > CAP - 1024**2:
        raise ValueError('Evidence staging cap exceeded')
    destination.parent.mkdir(parents=True, exist_ok=True)
    with source.open('rb') as src, destination.open('xb') as dst:
        shutil.copyfileobj(src, dst, 1024**2)
    if proof(destination) != pin or proof(source) != pin:
        raise ValueError('Source changed while preserving evidence')
    manifest.append(dict(name=destination.as_posix(), **pin))


def pack(spec, inputs, evidence):
    evidence.mkdir()
    manifest, runs = [], []
    for item in spec['legacy_runs']:
        folder = unique(inputs, item['run_id'], directory=True)
        checkpoint = json.loads((folder / 'CHECKPOINT.json').read_bytes())
        if checkpoint != item['checkpoint'] or checkpoint['next_control'] != 16 or checkpoint['controls_before_stop'] != 16:
            raise ValueError('Legacy checkpoint differs from recorded control audit')
        files = sorted(p for p in folder.rglob('*') if p.is_file() or p.is_symlink())
        if not 1 <= len(files) <= 64 or not (folder / 'checkpoint.pkl').is_file():
            raise ValueError('Legacy recovery files unavailable')
        names = []
        for source in files:
            relative = source.relative_to(folder)
            copy_file(source, evidence / 'legacy' / item['run_id'] / relative, manifest)
            names.append(relative.as_posix())
        present, missing = [], []
        for name in LOGS:
            source = folder.parent / name
            if source.exists():
                copy_file(source, evidence / 'legacy' / item['run_id'] / 'phase1_logs' / name, manifest)
                present.append(name)
            else:
                missing.append(name)
        audit_path = evidence / 'audits' / (item['run_id'] + '.json')
        audit_path.parent.mkdir(exist_ok=True)
        write_json(audit_path, item['audit'])
        runs.append(dict(run_id=item['run_id'], kernel_source=item['kernel_source'], files=names,
                         checkpoint=checkpoint, phase1_logs_present=present, phase1_logs_missing=missing))
    source = unique(inputs, 'AB_A_FTE_MANIFEST.json')
    if proof(source) != spec['heads_manifest']:
        raise ValueError('FTE manifest identity differs')
    declared = json.loads(source.read_bytes())
    if declared['files'] != spec['head_pins'] or len(declared['files']) != 7:
        raise ValueError('FTE head inventory differs')
    copy_file(source, evidence / 'heads' / source.name, manifest)
    for name, pin in spec['head_pins'].items():
        if Path(name).name != name or '\\' in name:
            raise ValueError('Invalid frozen head name')
        path = source.with_name(name)
        if proof(path) != pin:
            raise ValueError('FTE head identity differs')
        copy_file(path, evidence / 'heads' / name, manifest)
    return dict(status='EVIDENCE_PACKED_NO_SCIENTIFIC_CALLS', run_id=spec['run_id'], binding=spec['binding'],
                legacy_runs=runs, heads_manifest=spec['heads_manifest'], head_pins=spec['head_pins'],
                durable_native_reference=spec['durable_native_reference'], native_packet=spec['native_packet'], native_controls=0,
                model_queries=0, optimizer_updates=0, scientific_calls=0, automatic_replay=False, a03_open=False)


def cloud_job(spec, source_root, inputs=Path('/kaggle/input'), working=Path('/kaggle/working')):
    started = time.monotonic()
    evidence = working / spec['run_id']
    if evidence.exists():
        raise FileExistsError('Preserve the existing evidence attempt')
    def deadline(*_):
        raise TimeoutError('Evidence packaging deadline')
    old = signal.signal(signal.SIGALRM, deadline)
    signal.alarm(spec['active_seconds'])
    try:
        for name, pin in spec['modules'].items():
            if digest(Path(source_root) / name) != pin:
                raise ValueError('Frozen packer source differs')
        result = pack(spec, inputs, evidence)
        result['active_seconds'] = time.monotonic() - started
        compact(evidence / RESULT, result)
        files = [path for path in evidence.rglob('*') if path.is_file()]
        if len(files) > 128 or sum(path.stat().st_size for path in files) > CAP:
            raise ValueError('Final evidence inventory exceeds cloud cap')
        archive = archive_evidence(evidence, working, spec['run_id'])
        if archive['bytes'] > CAP:
            raise ValueError('Compressed evidence archive exceeds cloud cap')
        compact(working / RESULT, result)
        compact(working / RECEIPT, dict(status='EVIDENCE_ARCHIVED_AWAITING_DRIVE', run_id=spec['run_id'],
            result_status=result['status'], modules=spec['modules'], archive=archive, automatic_replay=False))
        return result
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old)
