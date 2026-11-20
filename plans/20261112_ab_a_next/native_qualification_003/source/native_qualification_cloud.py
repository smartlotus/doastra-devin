"""Bounded cloud native qualification using one existing PairBudget writer.

The parent only reads budget snapshots; each OS-gated child owns all charges
while it runs. Children are strictly sequential. No completed segment is replayed.
"""
import hashlib
import json
from pathlib import Path
import signal
import shutil
import re
import subprocess
import tarfile
import tempfile
import time

from qualification_process import publish,read,require,sha,spawn
import native_qualification as qualification


ZERO_COUNTS=dict(controls=0,physics_steps=0,resets=0,renders=0,restores=0,active_queries=0,
    shadow_queries=0,optimizer_updates=0,capture_controls=0,branch_controls=0)
LIMITS=dict(ZERO_COUNTS,controls=288,physics_steps=14400,renders=328,restores=40,
    active_queries=24,branch_controls=288,initial_controls=0)


def validate_spec(spec):
    require(re.fullmatch(r'ab_a_next_a2_native_20[0-9]{6}_[0-9]{3}',spec['run_id'])
        and spec['mode']=='A2_NATIVE_QUALIFICATION' and spec['active_seconds']==1500 and spec['limits']==LIMITS
        and spec['action_bounds_m']==[[.075,-.17],[.39,.17]] and spec['device']=='cuda:0'
        and spec['min_free_bytes']==12*1024**3 and spec['evidence_cap_bytes']==512*1024**2
        and spec['source_admission']['engineering_only'] is True,'Frozen finite qualification scope differs')
    original=dict(spec);binding=original.pop('binding')
    require(binding==hashlib.sha256(json.dumps(original,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest(),
        'Qualification specification binding differs')
    qualification.planned_units(spec['qualification'])


class BudgetView:
    """Read-only projection of the actual existing ledger;never another ledger."""
    def __init__(self,directory,spec):self.directory,self.spec=Path(directory),spec
    @property
    def value(self):
        path=self.directory/'BUDGET.json'
        if not path.exists():return dict(run_id=self.spec['run_id'],binding=self.spec['binding'],pending=None,counts=dict(ZERO_COUNTS))
        value=read(path)
        require(value['run_id']==self.spec['run_id'] and value['binding']==self.spec['binding'],'Foreign shared budget')
        return value
    @property
    def counts(self):return self.value['counts']


def stage_historical(archive,entry,admission,destination,deadline):
    require(Path(archive).stat().st_size==entry['uploaded']['bytes'] and sha(archive)==entry['uploaded']['sha256']
        ==admission['source_archive_sha256'],'Original accepted archive differs')
    indexed={r['name']:r for r in entry['files']};wanted={r[k]['name']:r[k] for r in admission['cuts'] for k in ('metadata','native')}
    require(len(indexed)==171 and len(wanted)==4 and all(indexed[k]==v for k,v in wanted.items()),'Source admission member pins differ')
    require(all(Path(name).name==name and '/' not in name and '\\' not in name for name in wanted),
        'Historical source staging requires simple original member names')
    destination.mkdir(exist_ok=False);seen=set()
    with tarfile.open(archive,'r|gz') as stream:
        for member in stream:
            require(time.monotonic()<deadline,'Historical staging deadline reached')
            require(member.isfile() and member.name in indexed and member.name not in seen
                and member.size==indexed[member.name]['bytes']<=128*1024**2,'Source archive member differs')
            seen.add(member.name);digest=hashlib.sha256()
            with stream.extractfile(member) as source:
                target=(destination/member.name).open('xb') if member.name in wanted else None
                try:
                    while block:=source.read(1024**2):
                        require(time.monotonic()<deadline,'Historical member staging deadline reached')
                        digest.update(block)
                        if target:target.write(block)
                finally:
                    if target:target.close()
            require(digest.hexdigest()==indexed[member.name]['sha256'],'Source member digest differs')
    require(seen==indexed.keys(),'Source archive member missing')
    return dict(archive_sha256=entry['uploaded']['sha256'],verified_members=len(seen),staged_members=list(wanted.values()),source_mutated=False)


def run_workers(spec,evidence,python,environment,source_root,source_directory,deadline):
    from cloud_journal_audit import records
    evidence=Path(evidence);source_root=Path(source_root)
    view=BudgetView(evidence,spec);process_proofs=[]
    worker_sha=sha(source_root/'native_qualification_worker.py')
    def stop_request():
        path=evidence/'STOP.json'
        if not path.exists():publish(path,dict(run_id=spec['run_id'],source='QUALIFICATION_PARENT_SEGMENT_FAILURE',automatic_replay=False))
    def worker_run(unit,*,stage,budget,receipt):
        require(time.monotonic()<deadline,'No native qualification segment time remains')
        case=evidence/'cases'/f"unit_{unit['order']:03d}"
        if stage=='start':case.mkdir(parents=True,exist_ok=False)
        else:require(case.is_dir(),'Original paused case is missing')
        segment=evidence/'workers'/f"unit_{unit['order']:03d}_{stage}"
        bound=dict(spec,**unit['qualification_spec'])
        payload=dict(spec=bound,unit=unit,stage=stage,receipt=receipt,case_directory=str(case),
            budget_directory=str(evidence),source_directory=str(source_directory),counts_before=dict(view.counts))
        result=spawn(python=python,environment=environment,source_root=source_root,entry_module='native_qualification_worker',
            source_sha256=worker_sha,payload=payload,directory=segment,cwd='/kaggle/working',deadline=deadline,stop_request=stop_request)
        proof=read(segment/'OS_VERIFIED.json');returned=read(segment/'RETURN.json')
        require(returned['returncode']==0 and returned['forced_exit'] is False
                and proof['actual_os_identity']['pid']==result['identity']['pid'],'Native worker OS exit proof differs')
        process_proofs.append(dict(directory=str(segment.relative_to(evidence)),gate_sha256=sha(segment/'OS_VERIFIED.json'),
            return_sha256=sha(segment/'RETURN.json'),identity=result['identity']))
        payload=result['payload'];journal=Path(payload['journal']['path'])
        require(journal.resolve().is_relative_to(case.resolve()) and not journal.is_symlink()
            and journal.stat().st_size==payload['journal']['bytes']<=512*1024 and sha(journal)==payload['journal']['sha256'],
            'Native journal segment identity differs')
        return dict(identity=result['identity'],terminal=payload['terminal'],checkpoint_receipt=payload['checkpoint_receipt'],
            budget_counts=payload['budget_counts'],records=records(journal.read_bytes(),deadline))
    result=qualification.run(spec['qualification'],budget=view,worker_run=worker_run,source_sha256=worker_sha)
    passed=(result['status']=='ENGINEERING_PREFIX_REPLAY_COMPARISON_PASS' and len(process_proofs)==40
        and len({(p['identity']['pid'],p['identity']['os_creation_identity']) for p in process_proofs})==40
        and all(view.counts[k]==v for k,v in qualification.CAPS.items()) and view.value['pending'] is None)
    if passed:
        for unit in result['units']:
            if 'comparison' in unit:unit['comparison']['process_identity_claim']='PARENT_OS_GATE_AND_DISTINCT_FRESH_PROCESSES_VERIFIED'
    result.update(status='NATIVE_ENGINEERING_REPLAY_COMPUTED' if passed else 'NATIVE_QUALIFICATION_INCOMPLETE',
        actual_cloud_driver_complete=passed,native_execution_comparison_pass=passed,native_qualified=False,
        durable_acceptance_required=True,process_proofs=process_proofs,run_id=spec['run_id'],binding=spec['binding'],
        limitation='Real replay comparison;full-byte durable archive and host acceptance still required. No method efficacy or new root outcome.')
    return result


def cloud_job(spec,source_root):
    from a02_cloud_runtime import setup
    from a02_cloud_native import exact_file
    from a02_interface_cloud import verify_modules,archive_evidence,compact
    from native_input_staging import stage_inputs
    import os
    working=Path('/kaggle/working')
    require(Path.cwd().resolve()==working,'Cloud working directory required')
    validate_spec(spec)
    require(shutil.disk_usage(working).free>=spec['min_free_bytes'] and not (working/'STOP').exists(),
        'Cloud free-space reserve or STOP blocks qualification')
    evidence=working/spec['run_id'];evidence.mkdir(exist_ok=False)
    started=time.monotonic();deadline=started+spec['active_seconds']-30
    failure=None;result=None;stage='setup'
    def timeout(*_):raise TimeoutError('Cumulative native qualification deadline reached')
    previous=signal.signal(signal.SIGALRM,timeout);signal.alarm(spec['active_seconds'])
    try:
        publish(evidence/'ATTEMPT.json',spec);verify_modules(Path(source_root),spec['modules'])
        bundle=working/spec['source_bundle']['name']
        require(bundle.name==spec['source_bundle']['name'] and bundle.stat().st_size==spec['source_bundle']['bytes']
            and sha(bundle)==spec['source_bundle']['sha256'],'Frozen source bundle differs')
        shutil.copyfile(bundle,evidence/bundle.name)
        with tempfile.TemporaryDirectory(prefix='ab-a-next-native-') as directory:
            python,environment,scene_root,teacher_manifest,_=setup(spec['runtime'],Path(directory))
            require(time.monotonic()<deadline,'Setup consumed finite active budget')
            library=Path('/usr/local/nvidia/lib64/libEGL_nvidia.so.0')
            require(library.is_file() and spec['render_vendor']=='NVIDIA','Qualified NVIDIA EGL library unavailable')
            icd=evidence/'NVIDIA_EGL.json';publish(icd,dict(file_format_version='1.0.0',ICD=dict(library_path=str(library))))
            environment['__EGL_VENDOR_LIBRARY_FILENAMES']=str(icd)
            environment={k:v for k,v in environment.items() if not k.startswith(('PYTHON','KAGGLE')) and
                k not in {'DOASTRA_GDRIVE_OAUTH_JSON','LD_PRELOAD'}}
            stage='inputs';processors,heads=stage_inputs(spec,Path('/kaggle/input'),evidence,teacher_manifest)
            pins=spec['runtime']['native_paths'];scene=exact_file(scene_root,pins['scene']['name'],pins['scene']['sha256'])
            env_source=exact_file(scene_root,pins['env']['name'],pins['env']['sha256']).parent
            entry=spec['source_archive_entry'];archive=exact_file(Path('/kaggle/input'),entry['uploaded']['name'],entry['uploaded']['sha256'])
            source_directory=evidence/'historical_inputs'
            staged=stage_historical(archive,entry,spec['source_admission'],source_directory,deadline)
            publish(evidence/'HISTORICAL_SOURCE_STAGE.json',staged)
            bound=dict(spec,scene=str(scene),env_source=str(env_source),processors=str(processors),heads=str(heads),
                source_root=str(Path(source_root).resolve()),deadline_monotonic=deadline,stop_root=str(working))
            stage='workers';result=run_workers(bound,evidence,python,environment,source_root,source_directory,deadline)
    except Exception as error:
        failure=dict(stage=stage,error_type=type(error).__name__,error=str(error)[:800],automatic_replay=False)
        publish(evidence/'CLOUD_FAILURE.json',failure)
    finally:
        signal.alarm(0);signal.signal(signal.SIGALRM,previous)
        if result is None:
            result=dict(run_id=spec['run_id'],binding=spec['binding'],status='NATIVE_QUALIFICATION_INCOMPLETE',
                units=qualification.planned_units(spec['qualification']),native_qualified=False,automatic_replay=False,
                actual_cloud_driver_complete=False,budget=BudgetView(evidence,spec).value)
        result.update(active_seconds=time.monotonic()-started,cloud_failure=failure,new_Y_labels=0,optimizer_updates=0,
            durable_acceptance_required=True,automatic_replay=False)
        compact(evidence/'NATIVE_QUALIFICATION_RESULT.json',result)
        archive=archive_evidence(evidence,working,spec['run_id'])
        compact(working/'NATIVE_QUALIFICATION_RESULT.json',result)
        compact(working/'NATIVE_QUALIFICATION_ARCHIVE_RECEIPT.json',dict(run_id=spec['run_id'],binding=spec['binding'],
            status='NATIVE_ENGINEERING_ARCHIVED_AWAITING_DRIVE',archive=archive,result_status=result['status'],
            native_qualified=False,automatic_replay=False))
    return result
