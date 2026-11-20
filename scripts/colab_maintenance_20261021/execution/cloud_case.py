"""Finite case runner inside an already owned VM; allocation/release stay outside.

Derived from the existing mainline cloud_runtime_r2 restore/Store interface.
No scientific model, loss, seed, input or serving implementation lives here.
"""
import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

from case_binding import commands, exact, extract, preflight, read, sha, validate, write


def config_valid(cfg):
    """Fail owner/hash/source/reference errors before constructing a Drive client."""
    case_path = Path(cfg['case_path'])
    if sha(case_path) != cfg['case_sha256']:
        raise ValueError('Execution case SHA differs')
    case = validate(read(case_path), cfg['owner_thread'])
    if cfg['contract_sha256'] != case['contract_sha256']:
        raise ValueError('Execution contract SHA differs')
    if sha(cfg['contract_path']) != case['contract_sha256']:
        raise ValueError('Original contract file differs')
    if sha(cfg['transport_path']) != cfg['transport_sha256']:
        raise ValueError('Frozen transport source differs')
    if read(cfg['namespace'])['line'] != case['namespace_request']:
        raise ValueError('Namespace/owner case line differs')
    for name, frozen in [('package', case['package']), ('environment', case['environment'])]:
        ref = cfg['references'][name]
        if not ref.get('file_id') or any(ref[k] != frozen[k] for k in ('bytes', 'sha256')):
            raise ValueError('Provider ' + name + ' reference differs')
    for name, frozen in case.get('external_assets', {}).items():
        if isinstance(frozen, dict) and 'path' in frozen:
            ref = cfg['references'][name]
            if not ref.get('file_id') or any(ref[k] != frozen[k] for k in ('bytes', 'sha256')):
                raise ValueError('Provider external asset differs: ' + name)
    expiry = read(cfg['access_path'])['expires_at_epoch']
    if expiry <= time.time() + 300:
        raise ValueError('Actual access expiry cannot cover initial save safety')
    if not cfg.get('endpoint'):
        raise ValueError('Exact owned endpoint required')
    return case


def act_counts(run):
    counts = {'model_load_entered': 0, 'strict_model_load_returned': 0,
              'query_entered': 0, 'query_returned': 0, 'served_action': 0, 'optimizer_updates': 0}
    for path in Path(run).glob('*_EVENTS.jsonl'):
        for line in path.read_text().splitlines():
            try:
                event = json.loads(line)['event']
            except (ValueError, KeyError):
                counts['truncated_event_tail'] = True; continue
            if event in counts:
                counts[event] += 1
    return counts


def accept_act(case, run, exits):
    expected = case['acceptance']; final = read(Path(run) / 'FINAL.json')
    counts = act_counts(run)
    if (exits != expected['child_exit_codes'] or final['status'] != expected['child_final_status']
            or final['exact_replay'] != expected['exact_replay']
            or counts['strict_model_load_returned'] != expected['model_loads']
            or counts['query_entered'] != expected['query_entered_A'] + expected['query_entered_B']
            or counts['query_returned'] != counts['query_entered']
            or counts['served_action'] != expected['served_A'] + expected['served_B']
            or final['optimizer_updates'] != 0):
        raise ValueError('Actual ACT serving counters/replay differ from frozen acceptance')
    for name in case['result_files']:
        if not (Path(run) / name).is_file():
            raise FileNotFoundError('Expected produced artifact absent: ' + name)
    return counts


def accept_mx(case, run, exits):
    final = read(Path(run)/'training/FINAL.json')
    if (exits != [0] or final['status'] != 'LOCAL_MINIMAL_LOOP_PASS_PENDING_PROVIDER_AND_RELEASE'
            or final['actual_call_counts'] != case['acceptance']['actual_call_counts']
            or final['actual_optimizer_updates'] != 8 or final['formal_updates'] != 0
            or final['native_rollouts'] != 0):
        raise ValueError('Actual MX scientific result differs')
    for name in ('THETA0_PROVIDER.json', 'C0-STEP2_PROVIDER.json', 'C1-STEP2_PROVIDER.json', 'EVIDENCE_PROVIDER.json'):
        receipt = read(Path(run)/name)
        if receipt.get('tier') != 'PROVIDER_API_FULL_BYTE_SHA256_READBACK':
            raise ValueError('Original MX generation provider proof absent')
    return final['actual_call_counts']


def partial_counts(line, run):
    if line == 'act_time': return act_counts(run)
    counts = {key:0 for key in ('current_forward', 'anchor_forward', 'backward', 'optimizer_returned')}
    for path in Path(run).glob('job/training/*/*_CALLS.jsonl'):
        for row in path.read_text().splitlines():
            try: event = json.loads(row)['event']
            except (ValueError, KeyError):
                counts['truncated_event_tail'] = True; continue
            if event in counts: counts[event] += 1
    return counts


def run(config_path):
    cfg = read(config_path); case = config_valid(cfg)
    # All local config identity checks precede provider calls and fresh work creation.
    root = Path(cfg['work']); root.mkdir(parents=True, exist_ok=False)
    spec = importlib.util.spec_from_file_location('finite_case_transport', cfg['transport_path'])
    tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
    api = tr.DriveAPI(tr.ShortAuth(cfg['access_path']))
    store = tr.Store(api, private=root/'private')
    line = case['namespace_request']
    result = {'status': 'FINITE_CHILD_FAILED', 'actual_counters': 'UNKNOWN_NOT_STARTED'}
    run_root = root/'run'; run_root.mkdir(); exits = []; passed = False
    write(root/'RUN_BINDING.json',cfg)
    write(root/'OWNER.json', dict(pid=os.getpid(), endpoint=cfg['endpoint'], owner_thread=cfg['owner_thread'],
        case_sha256=cfg['case_sha256'], case_id=case['case_id'],
        boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
        startticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]))
    def state(phase, **kw):
        tr.save(root/'STATE.json', dict(phase=phase, utc=time.time(), case_id=case['case_id'],
            owner_thread=cfg['owner_thread'], endpoint=cfg['endpoint'], **kw))
    def capacity(extra=0):
        lim = case['capacity']
        if shutil.disk_usage(root).free < lim['min_free_bytes'] + extra:
            raise RuntimeError('Actual disk free capacity insufficient')
        if sum(p.stat().st_size for p in run_root.rglob('*') if p.is_file()) > lim['max_output_bytes']:
            raise RuntimeError('Actual finite child output capacity exceeded')
    def get(name, target):
        ref = cfg['references'][name]
        with target.open('xb') as output:
            api.verify_bytes(ref['file_id'], ref['sha256'], ref['bytes'], output=output)
        exact(target, ref)
    def put(path, label):
        return store.put(path, line, case['task_id']+'-'+case['case_id'][:12]+'-'+label,
                         sha(path), path.stat().st_size)
    try:
        state('BIND_NAMESPACE')
        store.bind_namespace(read(cfg['namespace']), line)
        state('PROVIDER_PROBE')
        probe = root/'probe.json'; write(probe, dict(case_id=case['case_id'], endpoint=cfg['endpoint']))
        write(root/'PROVIDER_PROBE.json', put(probe, 'PROBE'))
        if sys.version_info[:2] != (3, 13):
            raise RuntimeError('Pinned wheelhouse requires actual CPython3.13')
        capacity(case['environment']['bytes'] * 3 + case['package']['bytes'] * 2)
        state('RESTORE_ENVIRONMENT')
        envtar = root/'environment.tar'; get('environment', envtar)
        frozen = root/'frozen'; extract(envtar, frozen)
        subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(root/'venv')], check=True)
        python = root/'venv/bin/python'
        with (root/'install.log').open('x') as log:
            subprocess.run([sys.executable, '-m', 'pip', '--python', str(python), 'install', '--no-index',
                '--require-hashes', '--find-links', str(frozen/'wheels'), '-r', str(frozen/'linux_requirements.lock')],
                stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run([sys.executable, '-m', 'pip', '--python', str(python), 'check'],
                stdout=log, stderr=subprocess.STDOUT, check=True)
        state('BIND_REAL_INPUTS')
        archive = root/'package.tar'; get('package', archive)
        packaged = root/'package'; extract(archive, packaged)
        for name, digest in case['package'].get('members_sha256', {}).items():
            member = (packaged/name).resolve(); member.relative_to(packaged.resolve())
            if sha(member) != digest:
                raise ValueError('Frozen child member differs: ' + name)
        bound = copy.deepcopy(case.get('external_assets', {})); assets = root/'assets'; assets.mkdir()
        for name, asset in bound.items():
            if isinstance(asset, dict) and 'path' in asset:
                target = assets/(name+Path(asset['path']).suffix); get(name, target); asset['path'] = str(target)
        bound_path = root/'BOUND_SPEC.json'; write(bound_path, bound)
        write(root/'PREFLIGHT.json', preflight(case, python, packaged, bound_path))
        env = dict(os.environ, **case['environment_overrides'], PYTHONPATH=str(packaged))
        job_config = root/'JOB_CONFIG.json'
        child_root = run_root if line == 'act_time' else run_root/'job'
        if line == 'mx01':
            write(job_config, dict(package_root=str(packaged), run_root=str(child_root), python=str(python),
                transport_path=cfg['transport_path'], access_path=cfg['access_path'],
                namespace=read(cfg['namespace']), line_id=line, endpoint=cfg['endpoint'],
                case_id=case['case_id'], storage=case['capacity']))
        for index, argv in enumerate(commands(case, python, packaged, bound_path, child_root, job_config)):
            capacity(case['capacity']['checkpoint_reserve_bytes'])
            state('CHILD_'+str(index))
            with (run_root/('child'+str(index)+'.log')).open('x') as log:
                process = subprocess.run(argv, cwd=packaged, env=env, stdout=log, stderr=subprocess.STDOUT)
            exits.append(process.returncode)
            write(run_root/('CHILD_'+str(index)+'_EXIT.json'), dict(argv=argv, returncode=process.returncode, utc=time.time()))
            if process.returncode:
                raise RuntimeError('Scientific child exited '+str(process.returncode)+'; downstream refused')
        counts = accept_act(case, run_root, exits) if line == 'act_time' else accept_mx(case, child_root, exits)
        passed = True
        result = dict(status='FINITE_CHILD_PASS_PENDING_SAVE_RELEASE', actual_counters=counts)
    except BaseException as exc:
        result = dict(status='FINITE_CHILD_FAILED', error_type=type(exc).__name__,
            message=str(exc), traceback=traceback.format_exc(), actual_counters=partial_counts(line, run_root))
    finally:
        write(root/'LOCAL_RESULT.json', dict(result, child_exit_codes=exits, owner_thread=cfg['owner_thread'],
            case_id=case['case_id'], contract_sha256=case['contract_sha256'], endpoint=cfg['endpoint']))
        state('FINAL_PERSISTENCE', child_pass=passed)
        final = root/'final.tar'
        with tarfile.open(final, 'x') as tf:
            for p in sorted(run_root.rglob('*')):
                if p.is_file() and 'private' not in p.relative_to(run_root).parts:
                    tf.add(p, arcname='run/'+p.relative_to(run_root).as_posix(), recursive=False)
            for name in ('OWNER.json', 'RUN_BINDING.json', 'LOCAL_RESULT.json', 'PROVIDER_PROBE.json', 'PREFLIGHT.json', 'BOUND_SPEC.json', 'JOB_CONFIG.json', 'install.log'):
                if (root/name).is_file(): tf.add(root/name, arcname=name, recursive=False)
            tf.add(cfg['case_path'], arcname='CASE_BINDING.json', recursive=False)
        try:
            receipt = put(final, 'FINAL')
            write(root/'FINAL_PROVIDER_RECEIPT.json', receipt)
            write(root/'FINAL.json', dict(result, child_pass=passed, terminal_provider_commit=True,
                provider=receipt, release_status='ORIGINAL_OWNER_CONTROLLER_MUST_CONFIRM',
                post_release_readback='ORIGINAL_OWNER_CONTROLLER_MUST_CONFIRM'))
        except BaseException as exc:
            write(root/'PERSISTENCE_ERROR.json', dict(error_type=type(exc).__name__, child_pass=passed))
        state('FINISHED', child_pass=passed)


if __name__ == '__main__':
    run(sys.argv[1])
