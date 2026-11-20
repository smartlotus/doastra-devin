"""Prospective failure-container recovery wrapper; unchanged original cold restore and ACT primitives."""
from pathlib import Path
import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time

try:
    from common import read, write, sha, unpack
except ModuleNotFoundError:
    from research.pusht_dataset192_cloud_20261022.common import read, write, sha, unpack

CONTEXT_KEYS = ('task_id', 'endpoint', 'notebook_uuid', 'source_packet_sha256')
MODELS = ('24_7101', '96_7101', '24_7102', '96_7102')


class Stopped(RuntimeError):
    pass


def original_counts(base):
    """Only original worker evidence counts; never substitute requested counts."""
    base = Path(base); formal = 0; engineering = 0; unknown = False
    imported=read(base/'RESUME_IMPORT_INTENT.json') if (base/'RESUME_IMPORT_INTENT.json').exists() else {}
    lower={v['model']:v.get('step',0) for v in imported.get('decisions',[])}
    steps=dict(lower)
    if imported: engineering=3
    for run in (base / 'runs').glob('*'):
        if not run.is_dir(): continue
        status = read(run / 'STATUS.json') if (run / 'STATUS.json').exists() else {}
        if run.name == 'qualification':
            if (run / 'QUALIFICATION.json').exists():
                engineering = read(run / 'QUALIFICATION.json').get('actual_optimizer_updates', 'UNKNOWN')
                if engineering == 'UNKNOWN': unknown = True
            elif (run / 'QUALIFICATION_STAGE1.json').exists():
                engineering = 2
                if status.get('event') not in ('QUALIFICATION_STAGE1_SAVED',): unknown = True
            elif status:
                engineering = status.get('step', 0); unknown = True
        else:
            steps[run.name]=max(lower.get(run.name,0),status.get('step',0))
            if status.get('event') not in ('COMPLETE_FIXED_FINAL', 'PAUSED'): unknown = True
    for intent in (base/'children').glob('*'):
        if not (intent/'EXIT.json').is_file() or read(intent/'EXIT.json').get('exit_code') != 0:
            unknown = True
    if imported and not (base/'RESUME_IMPORT.json').exists(): unknown=True
    formal=sum(steps.values())
    return dict(proven_formal_updates=formal, proven_engineering_updates=engineering,
                uncommitted_compute_unknown=unknown, evaluation_episodes=0)


def counts(base):
    base=Path(base)
    status=read(base/'runs/96_7102/STATUS.json') if (base/'runs/96_7102/STATUS.json').exists() else {}
    imported=(base/'PERSISTENCE_FAILURE_IMPORT_RESULT.json').exists()
    finals=read(base/'ORIGINAL_FINALS_VERIFIED.json')['models'] if (base/'ORIGINAL_FINALS_VERIFIED.json').exists() else []
    q=base/'runs/qualification/QUALIFICATION.json'
    stage=base/'runs/qualification/QUALIFICATION_STAGE1.json'
    engineering=read(q)['actual_optimizer_updates'] if q.exists() else (2 if stage.exists() else 0)
    return dict(proven_formal_updates=5000*len(finals)+max(2750 if imported else 0,status.get('step',0)),
        new_formal_optimizer_updates=status.get('new_optimizer_updates',0),
        proven_engineering_updates=engineering,evaluation_episodes=0,
        uncommitted_compute_unknown=(bool(status) or (base/'children/96_7102_recover-vm-loss').exists()) and
            status.get('event') not in ('COMPLETE_FIXED_FINAL','PAUSED') or any(
            not (p/'EXIT.json').exists() or read(p/'EXIT.json').get('exit_code') != 0
            for p in (base/'children').glob('*')),
        historical_uncommitted_compute_unknown=True,original_gpu_release_confirmed=False)


def run_child(base, python, package, run, mode, *, model=None, checkpoint=None, qualification=None):
    """One dispatch, event wait, existing scoped STOP; no model/IO in this parent."""
    base, package, run = Path(base), Path(package), Path(run)
    if (base / 'STOP').exists(): raise Stopped('Scoped STOP before child dispatch')
    argv = [str(python), '-B', '-m', 'portable_unit.train_worker', '--root', str(package),
            '--run', str(run), '--mode', mode]
    for name, value in (('--model-id', model), ('--checkpoint', checkpoint), ('--qualification', qualification)):
        if value is not None: argv.extend((name, str(value)))
    if mode=='recover-vm-loss':
        argv=[str(python),'-B',str(base/'packet/recovery/recovery_worker.py'),
              '--root',str(package),'--run',str(run),'--qualification',str(qualification),
              '--checkpoint',str(checkpoint),'--import-sha256',sha(run/'PERSISTENCE_FAILURE_IMPORT.json')]
    env = dict(os.environ, CUBLAS_WORKSPACE_CONFIG=':4096:8', HF_HUB_OFFLINE='1',
        PYTHONPATH=str(package), DOASTRA_ACCESS_FILE=str(base/'private/access.json'),
        DOASTRA_PROVIDER_PRIVATE=str(base/'private/provider'), DOASTRA_EXCHANGE_BASE=str(base),
        DOASTRA_PROVIDER_ENDPOINT=read(base/'JOB_CONFIG.json')['endpoint'], DOASTRA_QUALIFICATION_BASE=str(base))
    label = run.name + '_' + mode
    # Exclusive intent/log creation makes a repeated dispatcher fail before Popen.
    intent = base/'children'/label
    intent.mkdir(parents=True, exist_ok=False)
    write(intent/'INTENT.json', dict(argv=argv, epoch=time.time()))
    with (intent/'stdout.log').open('xb') as log:
        child = subprocess.Popen(argv, cwd=package, env=env, stdout=log, stderr=subprocess.STDOUT)
        owner = dict(pid=child.pid)
        try:
            proc = Path('/proc')/str(child.pid)
            owner.update(start_ticks=int((proc/'stat').read_text().rsplit(')', 1)[1].split()[19]),
                         boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip())
            write(intent/'OWNER.json', owner)
            while True:
                try:
                    code = child.wait(timeout=15); break
                except subprocess.TimeoutExpired:
                    if (base/'STOP').exists() and run.is_dir(): (run/'STOP').touch(exist_ok=True)
                    status = read(run/'STATUS.json') if (run/'STATUS.json').exists() else {'event':'STARTING'}
                    write(base/'STATE.json', dict(stage=mode, model=run.name, child=owner,
                          worker_status=status, epoch=time.time()))
        except BaseException:
            (base/'STOP').touch(exist_ok=True)
            if run.is_dir(): (run/'STOP').touch(exist_ok=True)
            # Keep the original Popen handle; never identify a child by PID alone.
            try: child.wait(timeout=300)
            except subprocess.TimeoutExpired: pass  # Unknown/live is explicitly non-releasable below.
            raise
        finally:
            if child.poll() is not None:
                log.flush(); os.fsync(log.fileno())
                log.close()
                write(intent/'EXIT.json', dict(child=owner, exit_code=child.returncode,
                      stdout_closed=True, epoch=time.time()))
    status = read(run/'STATUS.json') if (run/'STATUS.json').exists() else {}
    if status.get('event') in ('PAUSED', 'QUALIFICATION_STOPPED'): raise Stopped(status['event'])
    if code != 0: raise RuntimeError('Original ACT child failed: ' + label)
    expected = {'qualify-start':'QUALIFICATION_STAGE1_SAVED', 'qualify-resume':'QUALIFICATION_PASS',
                'train':'COMPLETE_FIXED_FINAL','resume':'COMPLETE_FIXED_FINAL','recover-vm-loss':'COMPLETE_FIXED_FINAL'}[mode]
    if status.get('event') != expected: raise ValueError('Child did not prove its expected terminal boundary')


def main(base):
    base = Path(base).resolve(); config = read(base/'JOB_CONFIG.json')
    context = {k: config[k] for k in CONTEXT_KEYS}
    if sys.platform != 'linux' or sys.version_info[:2] != (3, 13):
        raise RuntimeError('Existing qualified ACT wheelhouse requires Linux CPython 3.13')
    with (base/'CLOUD_OWNER.claim').open('x') as stream: stream.write(str(os.getpid()))
    if sha(base/'SOURCE_PACKET.tar') != context['source_packet_sha256']: raise ValueError('Source packet differs')
    unpack(base/'SOURCE_PACKET.tar', base/'packet', 4*1024**2)
    for name, spec in read(base/'packet/PACKET_MANIFEST.json').items():
        path = (base/'packet'/name).resolve(); path.relative_to(base/'packet')
        if path.stat().st_size != spec['bytes'] or sha(path) != spec['sha256']:
            raise ValueError('Frozen source packet member differs')
    package = base/'packet/formal'; sys.path.insert(0, str(package)); sys.path.insert(0, str(base/'packet'))
    from portable_unit.manifest import stage, verify, inside
    from portable_unit.access_boundary import from_manifest, complete_unit, restore_sequence
    from portable_unit.provider_persistence import Publisher
    from research.pusht_dataset192_export_fix_20261023.sharded import restore
    from portable_unit.formal_identity import contract
    manifest = read(package/'manifest.json')
    if sha(package/'manifest.json') != config['deployment_manifest_sha256']:
        raise ValueError('Actual deployment manifest differs from the host binding')
    if manifest['status'] != 'BUDGET_FROZEN': raise ValueError('Unadmitted deployment cannot run')
    frozen = read(package/'FORMAL_EXECUTION_CONTRACT.json')
    if frozen['contract_id'] != config['training_contract_id']: raise ValueError('Training contract differs')
    os.environ.update(DOASTRA_ACCESS_FILE=str(base/'private/access.json'),
        DOASTRA_PROVIDER_PRIVATE=str(base/'private/provider'), DOASTRA_EXCHANGE_BASE=str(base),
        DOASTRA_PROVIDER_ENDPOINT=context['endpoint'])
    boundary = from_manifest(package, manifest); publisher = Publisher.from_manifest(package, manifest, boundary)
    def state(phase): write(base/'STATE.json', dict(stage=phase, epoch=time.time()))
    def stop():
        if (base/'STOP').exists(): raise Stopped('Scoped STOP before next phase')
    def get(ref, target):
        stop()
        with complete_unit(boundary), Path(target).open('xb') as out:
            n = publisher.store.api.verify_bytes(ref['file_id'], ref['sha256'], ref['bytes'], output=out)
            out.flush(); os.fsync(out.fileno())
        if n != ref['bytes'] or sha(target) != ref['sha256']: raise ValueError('Provider input identity differs')
    final = None
    try:
        environment = frozen['training_environment']
        data = read(package/'evidence/DATASET_PROVIDER_REF.json')
        minimum = environment['bytes']*3 + data['artifact']['bytes']*2 + 8*1024**3
        if shutil.disk_usage(base).free < minimum: raise RuntimeError('Actual cold restore storage unavailable')
        state('RESTORE_EXISTING_ENVIRONMENT'); get(environment, base/'environment.tar')
        unpack(base/'environment.tar', base/'environment', environment['bytes'])
        subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(base/'venv')], check=True)
        python = base/'venv/bin/python'
        with (base/'install.log').open('xb') as log:
            subprocess.run([sys.executable, '-m', 'pip', '--python', str(python), 'install', '--no-index',
                '--require-hashes', '--find-links', str(base/'environment/wheels'),
                '-r', str(base/'environment/linux_requirements.lock')], stdout=log, stderr=subprocess.STDOUT, check=True)
            subprocess.run([sys.executable, '-m', 'pip', '--python', str(python), 'check'],
                           stdout=log, stderr=subprocess.STDOUT, check=True)
        state('RESTORE_ORIGINAL_DATA192'); get(data['descriptor'], base/'DESCRIPTOR.json')
        descriptor = read(base/'DESCRIPTOR.json')
        if descriptor['parts'] != data['parts'] or descriptor['artifact'] != data['artifact']:
            raise ValueError('Original ordered DATA192 descriptor differs')
        class DataBoundary:
            def ensure(self): stop(); return boundary.ensure()
            @property
            def inflight(self): return boundary.inflight
            @inflight.setter
            def inflight(self, value): boundary.inflight = value
        proof = restore(descriptor, lambda: publisher.store.api, DataBoundary(), base/'dataset.tar')
        write(base/'DATA_RESTORE.json', proof)
        stage(base/'dataset.tar', data['artifact']['sha256'], base/'dataset')
        if sha(base/'dataset/manifest.json') != frozen['data_manifest_sha256']:
            raise ValueError('Actual original data manifest differs')
        for asset in read(package/'data_manifest.json')['assets']:
            src = inside(base/'dataset', asset['relative_path']); dest = inside(package, asset['relative_path'])
            dest.parent.mkdir(parents=True, exist_ok=True)
            os.link(src, dest)
        state('RESTORE_PINNED_BACKBONE')
        ref = read(package/'evidence/BACKBONE_PROVIDER_REF.json')['provider_receipt']
        get(ref, package/manifest['runtime']['backbone'])
        verify(package); contract(package, manifest)
        recovery=base/'packet/recovery'
        scope=read(recovery/'RECOVERY_SCOPE.json')
        if sha(recovery/'RECOVERY_SCOPE.json')!=config['recovery_scope_sha256']:
            raise ValueError('Prospective recovery scope differs')
        if (scope['original_training_contract_id']!=frozen['contract_id'] or
                scope['logical_final_updates']!=20000 or scope['max_new_formal_updates']!=2250
                or scope['fresh_qualification_updates']!=3):
            raise ValueError('Original scientific workload differs')
        for name,digest in scope['evidence_sha256'].items():
            if sha(inside(recovery,name))!=digest:raise ValueError('Frozen recovery evidence differs')
        # Preserve and independently verify three completed finals; never train them again.
        verified=[]
        for model in MODELS[:3]:
            first=recovery/'completed_models'/model
            completed=read(first/'MODEL_MANIFEST.json');first_ref=read(first/'CHECKPOINT_PROVIDER_REF.json')
            if completed['model_id']!=model or read(first/'FINAL_COMMITTED.json')['step']!=5000:
                raise ValueError('Original fixed final missing')
            with complete_unit(boundary):
                n=publisher.store.api.verify_bytes(first_ref['file_id'],first_ref['sha256'],first_ref['bytes'])
            if n!=first_ref['bytes']:raise ValueError('Original final archive differs')
            output=base/'outputs/deliverables/pusht_formal_act_20261022'/model
            output.mkdir(parents=True,exist_ok=False)
            for name in ('MODEL_MANIFEST.json','CHECKPOINT_PROVIDER_REF.json','FINAL_COMMITTED.json','RUN.json','TERMINAL.json'):
                with (output/name).open('xb') as stream:stream.write((first/name).read_bytes())
            verified.append(model)
            write(base/'ORIGINAL_FINALS_VERIFIED.json',dict(models=verified,new_optimizer_updates=0))
        state('IMPORT_VERIFIED_FAILURE_CONTAINER')
        sys.path.insert(0,str(recovery))
        from import_capsule import import_original
        binding=read(recovery/'CAPSULE_BINDING.json')
        archive=base/'failure_container.tar';get(binding['failure_backup_provider'],archive)
        imported=import_original(archive,base/'runs/96_7102',binding)
        write(base/'PERSISTENCE_FAILURE_IMPORT_RESULT.json',imported)
        decisions=[dict(model='96_7102',mode='recover-vm-loss',checkpoint=imported['checkpoint'])]
        # Fail platform drift before spending qualification optimizer calls.
        code = ('import json,sys; from pathlib import Path; '
                'from portable_unit.environment import qualify_environment; '
                'from portable_unit.manifest import read; '
                'actual=qualify_environment(Path(sys.argv[1]),read(Path(sys.argv[1])/"manifest.json")); '
                'expected=read(Path(sys.argv[2]))["platform"]; '
                'assert actual==expected, "Original capsule platform differs"; '
                'print(json.dumps(actual))')
        env=dict(os.environ,PYTHONPATH=str(package),CUBLAS_WORKSPACE_CONFIG=':4096:8')
        with (base/'platform_precheck.log').open('xb') as log:
            subprocess.run([str(python),'-B','-c',code,str(package),imported['checkpoint']],
                           env=env,cwd=package,stdout=log,stderr=subprocess.STDOUT,check=True)
        qrun=base/'runs/qualification';qualification=qrun/'QUALIFICATION.json'
        state('FRESH_QUALIFICATION_TWO_PROCESSES')
        run_child(base,python,package,qrun,'qualify-start')
        split=read(qrun/'QUALIFICATION_STAGE1.json')['split_receipt']
        run_child(base,python,package,qrun,'qualify-resume',checkpoint=split)
        q = read(qualification)
        if q['status'] != 'PASS' or q['actual_optimizer_updates'] != 3 or q['formal_optimizer_updates'] != 0:
            raise ValueError('Actual finite qualification accounting differs')
        if tuple(v['id'] for v in frozen['experiment']['model_order']) != MODELS:
            raise ValueError('Registered model order differs')
        for decision in decisions:
            model=decision['model']
            if decision['mode']=='already_complete': continue
            stop(); state('FORMAL_' + model)
            run_child(base, python, package, base/'runs'/model, decision['mode'], model=model,
                      checkpoint=decision.get('checkpoint'), qualification=qualification)
            # Export in the pinned environment, after the GPU process exits.
            argv = [str(python), '-B', '-m', 'portable_unit.export_cli', '--root', str(package),
                    '--run', str(base/'runs'/model), '--project-output', str(base/'outputs')]
            env = dict(os.environ, PYTHONPATH=str(package), CUBLAS_WORKSPACE_CONFIG=':4096:8')
            with (base/(model+'_export.log')).open('xb') as log:
                subprocess.run(argv, env=env, cwd=package, stdout=log, stderr=subprocess.STDOUT, check=True)
        final = dict(status='FOUR_FORMAL_MODELS_PROVIDER_VERIFIED', models=list(MODELS), **counts(base))
        if final['proven_formal_updates'] != 20000: raise ValueError('Formal update accounting differs')
    except Stopped as exc:
        final = dict(status='PAUSED_SAFE_BOUNDARY', reason=str(exc), **counts(base))
    except BaseException as exc:
        # Public error type only; credentials and HTTP exception bodies stay out.
        final = dict(status='FORMAL_EXECUTION_INCOMPLETE', error_type=type(exc).__name__, **counts(base))
    finally:
        final = final or dict(status='FORMAL_EXECUTION_INCOMPLETE', **counts(base))
        children = list((base/'children').glob('*'))
        closed = all((p/'EXIT.json').is_file() and read(p/'EXIT.json').get('stdout_closed') for p in children)
        uncertain = [p.relative_to(base).as_posix() for p in (base/'runs').glob('*/STATUS.json')
                     if read(p).get('event') == 'PERSISTENCE_UNKNOWN']
        write(base/'FINAL.json', dict(final, **context,
            all_training_children_closed=closed, persistence_unknown_status_paths=uncertain,
            release_eligible=closed and not uncertain and not final['uncommitted_compute_unknown'] and final['status'] in ('FOUR_FORMAL_MODELS_PROVIDER_VERIFIED', 'PAUSED_SAFE_BOUNDARY'),
            remote_boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), completed_epoch=time.time()))
        state('CLOSED' if closed else 'TRAINING_CHILD_STOP_UNCONFIRMED')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(); parser.add_argument('--base', required=True)
    main(parser.parse_args().base)
