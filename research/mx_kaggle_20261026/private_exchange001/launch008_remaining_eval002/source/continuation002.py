"""Two-stage owned MX preparation/continuation; packet010 is read-only."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

from research.pusht_act_pool_20261021.portable_unit.manifest import read, sha, atomic
from research.mx_kaggle_20261026.private_exchange001 import entry as original, packet, runtime
from research.mx_kaggle_20261025 import cloud_prepare, scientific_entry

MANIFEST='7f5c403dd1ab9d83b4554faf284338bcdc72315e6608618f43cbda2d9883dab8'
RECEIPTS=('CLOUD_PREPARATION_FINAL.json','PREPARED_INPUTS.json','CLOUD_PREPARE_CONFIG.json',
          'control/EXIT.json','control/GROUP_CLOSED.json','package/MX_MOUNTED_READY.json')


def boot():
    return Path('/proc/sys/kernel/random/boot_id').read_text().strip()


def private_path(path):
    Path(path).resolve().relative_to(Path('/tmp').resolve())


def admission(path, expected):
    if sha(path)!=expected:raise ValueError('Exact root admission required')
    cfg=read(path)
    if cfg['schema']!='mx.preparation-continuation002' or cfg['entry_sha256']!=sha(__file__):
        raise ValueError('Exact prospective source required')
    if cfg['boot_id']!=boot() or not cfg['endpoint'] or not cfg['owner_nonce']:
        raise ValueError('Exact owned runtime identity required')
    if cfg['manifest_sha256']!=MANIFEST or sha(Path(cfg['source'])/'MX_EXECUTION_PACKET.json')!=MANIFEST:
        raise ValueError('Exact packet010 required')
    manifest=read(Path(cfg['source'])/'MX_EXECUTION_PACKET.json')
    for module in (original,packet,runtime,cloud_prepare,scientific_entry):
        name=module.__name__.replace('.','/')+'.py'
        expected_source=manifest['files'][name]['sha256']
        if sha(module.__file__)!=expected_source or sha(Path(cfg['source'])/name)!=expected_source:
            raise ValueError('Executing original module differs from packet010')
    if sha(cfg['mounts'])!=cfg['mounts_sha256']:raise ValueError('Exact mounted inputs required')
    if type(cfg['preparation_seconds']) is not int or not 1<=cfg['preparation_seconds']<=1800:
        raise ValueError('Original finite preparation cap required')
    for key in ('preparation','control'):private_path(cfg[key])
    paths=[Path(cfg[k]).resolve() for k in ('preparation','control','source')]
    if any(a==b or a in b.parents or b in a.parents for i,a in enumerate(paths) for b in paths[i+1:]):
        raise ValueError('Separate source/preparation/control required')
    deadline=cfg['provider_deadline_epoch']
    if type(deadline) not in (int,float) or not __import__('math').isfinite(deadline) or deadline<=time.time():
        raise ValueError('Root finite provider deadline required')
    return cfg


def exact_prepared(cfg):
    work=Path(cfg['preparation']);final=read(work/'CLOUD_PREPARATION_FINAL.json')
    prepared=read(work/'PREPARED_INPUTS.json');execution=final['execution']
    if (final['status']!='MX_CLOUD_INPUTS_PREPARED' or final['prepared']!=prepared
        or execution['status']!='PREPARATION_EXITED' or execution['returncode']!=0
        or execution['group_closed'] is not True or execution!=read(work/'control/EXIT.json')
        or read(work/'control/GROUP_CLOSED.json')['live_group_members']!=[] or (work/'STOP').exists()):
        raise ValueError('Actual complete owned preparation required')
    if prepared['environment_plan_sha256']!=packet.PLAN or prepared['package']!=str(work/'package'):
        raise ValueError('Prepared source identity mismatch')
    actual=read(work/'CLOUD_PREPARE_CONFIG.json')
    expected_mounts={k:str(Path(v).resolve()) for k,v in read(cfg['mounts']).items()}
    if (actual['packet']!=str(Path(cfg['source']).resolve()) or actual['plan_sha']!=packet.PLAN
        or actual['mounts']!=expected_mounts or actual['seconds']!=cfg['preparation_seconds']):
        raise ValueError('Original setup inputs/admission mismatch')
    cloud_prepare.environment.verify_packet(work/'package',packet.PLAN)
    return {name:sha(work/name) for name in RECEIPTS}


def setup(path,expected):
    cfg=admission(path,expected);control=Path(cfg['control'])
    if Path(cfg['preparation']).exists():raise FileExistsError('No adoption or repeat of existing preparation')
    remaining=cfg['provider_deadline_epoch']-time.time()
    if remaining<cfg['preparation_seconds']+60:raise TimeoutError('Insufficient setup/closeout window')
    control.mkdir(parents=True,exist_ok=False,mode=0o700)
    deadline=time.monotonic()+remaining
    atomic(control/'SETUP_INTENT.json',dict(admission_sha256=expected,boot_id=boot(),
        provider_deadline_monotonic=deadline))
    # Existing observable setup only: no SETTINGS, short grant or model entry.
    result=original.prepare_observed(cfg['source'],cfg,cfg['mounts'])
    if result['status']!='MX_CLOUD_INPUTS_PREPARED':
        return dict(status='PREPARATION_INCOMPLETE_NO_SCIENCE')
    refs=exact_prepared(cfg)
    receipt=dict(status='MX_EXACT_PREPARATION_ACCEPTED_NO_SCIENCE',admission_sha256=expected,
        boot_id=boot(),endpoint=cfg['endpoint'],owner_nonce=cfg['owner_nonce'],
        preparation=cfg['preparation'],provider_deadline_monotonic=deadline,
        receipts=refs,formal_execution_admitted=False)
    atomic(control/'ACCEPTED_PREPARATION.json',receipt)
    return dict(status=receipt['status'],receipt_sha256=sha(control/'ACCEPTED_PREPARATION.json'))


def resume(path,expected,receipt_sha,settings,settings_sha):
    cfg=admission(path,expected);control=Path(cfg['control']);receipt=control/'ACCEPTED_PREPARATION.json'
    if sha(receipt)!=receipt_sha:raise ValueError('Root must bind exact accepted preparation')
    accepted=read(receipt);intent=read(control/'SETUP_INTENT.json')
    if (accepted['status']!='MX_EXACT_PREPARATION_ACCEPTED_NO_SCIENCE'
        or accepted['admission_sha256']!=expected or intent['admission_sha256']!=expected
        or accepted['boot_id']!=boot() or accepted['endpoint']!=cfg['endpoint']
        or accepted['owner_nonce']!=cfg['owner_nonce'] or accepted['preparation']!=cfg['preparation']
        or accepted['provider_deadline_monotonic']!=intent['provider_deadline_monotonic']
        or accepted['receipts']!=exact_prepared(cfg)):
        raise ValueError('Accepted runtime/preparation changed')
    if sha(settings)!=settings_sha:raise ValueError('Root-frozen science settings required')
    value=read(settings)
    # Preserve original scientific profile gate BEFORE any credential read.
    original.validate_settings(value)
    if (value['preparation']!=cfg['preparation'] or value['endpoint']!=cfg['endpoint']
        or value['boot_id']!=cfg['boot_id'] or value['overlay_manifest_sha256']!=MANIFEST):
        raise ValueError('Science must bind this exact preparation/runtime')
    remaining=min(cfg['provider_deadline_epoch']-time.time(),accepted['provider_deadline_monotonic']-time.monotonic())
    if remaining<value['wall_seconds']+60:raise TimeoutError('Remaining provider window insufficient')
    for key in ('run_root','control','configuration_directory','access_path'):
        if Path(value[key]).exists():raise FileExistsError('Fresh science only; no replay')
    if Path(value['control']).resolve()==control.resolve():raise ValueError('Separate continuation control required')
    # Exclusive once-only intent. Later failures are retained and require root reconciliation.
    with (control/'SCIENCE_CONTINUATION_INTENT.json').open('x') as out:
        json.dump(dict(settings_sha256=settings_sha,receipt_sha256=receipt_sha),out)
        out.flush();os.fsync(out.fileno())
    package=Path(cfg['preparation'])/'package'
    packet.stage(cfg['source'],MANIFEST,package)
    configured=packet.configure(settings,settings_sha,value['configuration_directory'])
    runtime.validate(configured['runtime_config'],configured['runtime_sha256'])
    job=read(configured['runtime_config'])
    scientific_entry.command(cfg['preparation'],packet.PLAN,job['job_config'],job['job_config_sha256'])
    original.stage_access(value['bootstrap_path'],value['bootstrap_sha256'],value['access_path'],
                          max(value['job_profile']['next_unit_validity_seconds']['initial'],
                              value['job_profile']['save_reserve_seconds']+60)+15)
    env=dict(os.environ,**cloud_prepare.environment.CHILD_ENV,PYTHONPATH=str(package))
    command=[str(Path(cfg['preparation'])/'joint_environment/venv/bin/python'),'-B','-m',
        'research.mx_kaggle_20261026.private_exchange001.runtime','supervise',
        '--config',configured['runtime_config'],'--sha256',configured['runtime_sha256']]
    result=subprocess.run(command,cwd=package,env=env,timeout=value['wall_seconds']+30)
    if result.returncode not in (0,2):raise RuntimeError('Original supervisor did not close normally')
    return read(value['public_result'])


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('setup','continue'))
    p.add_argument('--admission',required=True);p.add_argument('--admission-sha256',required=True)
    p.add_argument('--receipt-sha256');p.add_argument('--settings');p.add_argument('--settings-sha256')
    a=p.parse_args()
    if a.phase=='continue' and not all((a.receipt_sha256,a.settings,a.settings_sha256)):
        p.error('continue requires exact receipt and settings hashes')
    result=setup(a.admission,a.admission_sha256) if a.phase=='setup' else resume(
        a.admission,a.admission_sha256,a.receipt_sha256,a.settings,a.settings_sha256)
    print(json.dumps(result));return 0


if __name__=='__main__':raise SystemExit(main())
