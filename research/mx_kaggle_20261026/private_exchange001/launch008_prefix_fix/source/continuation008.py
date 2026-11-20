"""Explicit finite operational revision; NOT a measured-profile acceptance."""
import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
import shutil
import time

from research.pusht_act_pool_20261021.portable_unit.manifest import read,sha,atomic
from research.mx_kaggle_20261026.private_exchange001 import runtime as original, binding, packet

PACKAGE='research.mx_kaggle_20261026.private_exchange001.profile_binding001.continuation008'
OLD_PREFIX='3bba7d0ae02148c67de70af939bf7567301e36f7f4f3f679a4846ba91c58dffa'
NEW_PREFIX='5cdc7f95305f6bb34d89733c8d40f6d5e1044686f352314a6f7b4435c1755c16'
OLD_EXPRESSION=b"'PREFIX-'+item.relative_to(directory).as_posix().replace('/','-')"
NEW_EXPRESSION=b"'PREFIX-'+digest(item.relative_to(directory).as_posix())"
PREVIOUS='3937dd62b8f3741bc8a49f1fbac1b12874d9ed7ec681776e47ac45c82bfc6c9e'
POLICY=dict(schema='mx.operational-envelope008-prefix-publication',basis='ROOT_PROSPECTIVE_ENGINEERING_LIMITS_NOT_MEASURED',
    authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; root explicit continuation008 prefix publication revision',
    wall_seconds=2400,publication_seconds=600,stop_grace_seconds=600,
    exchange_timeout_seconds=120,save_reserve_seconds=180,
    next_unit_validity_seconds=2700,scientific_updates=500,scientific_episodes=24,
    extra_diagnostic_updates=0,extra_diagnostic_native_calls=0,
    timeout_semantics='SAFE_STOP_REQUEST_THEN_HARD_CLOSEOUT; interrupted native UNKNOWN; no automatic replay',
    prefix_original_sha256=OLD_PREFIX,prefix_prospective_sha256=NEW_PREFIX,
    prior_attempt='MX007_FAILED_NO_AUTOMATIC_REPLAY',
    prior_consumed=dict(controls=49,physics=2450,renders=6,updates=0,episodes=0),
    measured_profile_pass=False)


def compile_settings(template,expected,output):
    if sha(template)!=expected:raise ValueError('Root-frozen input settings required')
    value=read(template)
    for key in ('wall_seconds','publication_seconds','stop_grace_seconds'):value[key]=POLICY[key]
    value['job_profile'].update(exchange_timeout_seconds=120,save_reserve_seconds=180,
        worst_case_safe_boundary_seconds=600,
        next_unit_validity_seconds=dict.fromkeys(('initial','checkpoint','episode','save'),2700))
    # Capacity budget is derived from the actual prepared filesystem, NOT predicted
    # output size. Reserve 2GiB untouched and room for run + final uncompressed tar.
    disk=shutil.disk_usage(value['preparation']);floor=2*1024**3;capsule_reserve=1024**3
    output_cap=(disk.free-floor-64*1024**2)//2
    if output_cap<=capsule_reserve:raise ValueError('Insufficient actual capacity for operational envelope')
    value['job_profile']['storage']=dict(max_output_bytes=output_cap,min_free_bytes=floor,
                                        checkpoint_reserve_bytes=capsule_reserve)
    value['storage_observation']=dict(path=value['preparation'],free=disk.free,total=disk.total,
        observed_epoch=time.time(),basis='ACTUAL_CAPACITY_WITH_CHOSEN_LIMITS_NOT_OUTPUT_SIZE_MEASUREMENT',
        allocation_rule='(free-2GiB-64MiB)//2; 1GiB next-generation reserve; no deletion')
    value['operational_revision']=dict(POLICY,source_sha256=sha(__file__))
    value['note']='Prospective engineering limits, NOT observed runtime or measured safe-stop guarantee'
    atomic(Path(output),value)
    return dict(settings_sha256=sha(output),measured_profile_pass=False)


def validate_revision(config,digest):
    cfg,job=original.validate(config,digest)
    revision=cfg['operational_revision']
    if revision!=dict(POLICY,source_sha256=sha(__file__)):
        raise ValueError('Exact root operational revision/source required')
    for key in ('wall_seconds','publication_seconds','stop_grace_seconds'):
        if cfg[key]!=POLICY[key]:raise ValueError('Frozen operational wall changed')
    if (job['save_reserve_seconds']!=180 or job['exchange_timeout_seconds']!=120
        or job['worst_case_safe_boundary_seconds']!=600
        or job['next_unit_validity_seconds']!=dict.fromkeys(('initial','checkpoint','episode','save'),2700)):
        raise ValueError('Operational envelope changed')
    return cfg,job


class TimedBoundary(binding.MailboxBoundaryAccess):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs);self.previous=time.monotonic()

    def boundary(self,event_kind,unit_id,*,save_only=False):
        started=time.monotonic()
        result=super().boundary(event_kind,unit_id,save_only=save_only)
        ended=time.monotonic()
        row=dict(event_kind=event_kind,unit_id=unit_id,
            elapsed_since_previous_accepted_boundary_s=started-self.previous,
            boundary_access_seconds=ended-started,status=result['status'],
            measured_worst_case=False,epoch=time.time())
        with (self.run/'OPERATIONAL_BOUNDARY_TIMES.jsonl').open('a',encoding='utf-8') as out:
            out.write(json.dumps(row)+'\n');out.flush();os.fsync(out.fileno())
        self.previous=ended
        return result


@contextmanager
def timing():
    previous=binding.MailboxBoundaryAccess;direct=original.MailboxBoundaryAccess
    binding.MailboxBoundaryAccess=TimedBoundary;original.MailboxBoundaryAccess=TimedBoundary
    try:yield
    finally:binding.MailboxBoundaryAccess=previous;original.MailboxBoundaryAccess=direct


@contextmanager
def prefix_binding():
    # Additional admitted runtime source, like the existing mailbox/timing binding.
    # All original on-disk source validators still execute unchanged.
    import ast
    from research.act_time_mix_20261021.formal_v1 import prefix
    candidate = Path(__file__).with_name('prefix_prospective.py')
    if sha(prefix.__file__) != OLD_PREFIX or sha(candidate) != NEW_PREFIX:
        raise ValueError('Exact old and prospective prefix source required')
    old = Path(prefix.__file__).read_bytes()
    if old.count(OLD_EXPRESSION) != 1 or candidate.read_bytes() != old.replace(OLD_EXPRESSION, NEW_EXPRESSION):
        raise ValueError('Only the admitted publication expression may differ')
    saved = prefix.run
    if saved.__code__.co_filename != prefix.__file__:
        raise ValueError('Original prefix function already replaced')
    function = next(n for n in ast.parse(candidate.read_bytes()).body
                    if isinstance(n, ast.FunctionDef) and n.name == 'run')
    namespace = dict(prefix.__dict__)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(candidate), 'exec'), namespace)
    prefix.run = namespace['run']
    try: yield
    finally: prefix.run = saved


def worker(config,digest):
    validate_revision(config,digest)
    with timing(), prefix_binding():return original.worker(config,digest)


def supervise(config,digest):
    validate_revision(config,digest)
    old_package=original.__package__;original.__package__=PACKAGE
    try:
        with timing():return original.supervise(config,digest)
    finally:original.__package__=old_package


def continue_prepared(previous_entry,admission,admission_sha,receipt_sha,settings,settings_sha):
    if sha(previous_entry)!=PREVIOUS:raise ValueError('Exact continuation002 source required')
    if sha(settings)!=settings_sha:raise ValueError('Root-frozen settings required')
    values=read(settings)
    if values.get('operational_revision')!=dict(POLICY,source_sha256=sha(__file__)):
        raise ValueError('Explicit prospective revision required; old measured admission not reused')
    spec=importlib.util.spec_from_file_location('mx_exact_continuation002',previous_entry)
    previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
    configure=packet.configure
    def revised_configure(*args):
        result=configure(*args);old=read(result['runtime_config'])
        package=Path(values['preparation'])/'package'
        target=package/Path(PACKAGE.replace('.','/'))/'runtime.py'
        target.parent.mkdir(parents=True,exist_ok=True)
        with target.open('xb') as out:out.write(Path(__file__).read_bytes())
        if sha(target)!=sha(__file__):raise ValueError('Prospective source staging changed')
        candidate=Path(__file__).with_name('prefix_prospective.py')
        if sha(candidate)!=NEW_PREFIX:raise ValueError('Prospective prefix changed')
        with target.with_name('prefix_prospective.py').open('xb') as out:out.write(candidate.read_bytes())
        old['operational_revision']=values['operational_revision']
        revised=Path(result['runtime_config']).with_name('RUNTIME_OPERATIONAL008.json')
        atomic(revised,old)
        return dict(result,runtime_config=str(revised),runtime_sha256=sha(revised))
    process=previous.subprocess
    class Routing:
        def __getattr__(self,key):return getattr(process,key)
        def run(self,argv,**kwargs):
            argv=list(argv)
            if argv[2:5]!=['-m','research.mx_kaggle_20261026.private_exchange001.runtime','supervise']:
                raise ValueError('Only original supervisor route may change')
            argv[3]=PACKAGE+'.runtime'
            return process.run(argv,**kwargs)
    packet.configure=revised_configure;previous.subprocess=Routing()
    try:return previous.resume(admission,admission_sha,receipt_sha,settings,settings_sha)
    finally:packet.configure=configure;previous.subprocess=process


def main():
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('compile','continue','worker','supervise'))
    for key in ('template','template-sha256','output','previous-entry','admission','admission-sha256',
                'receipt-sha256','settings','settings-sha256','config','sha256'):p.add_argument('--'+key)
    a=p.parse_args()
    if a.phase=='compile':result=compile_settings(a.template,a.template_sha256,a.output)
    elif a.phase=='continue':result=continue_prepared(a.previous_entry,a.admission,a.admission_sha256,a.receipt_sha256,a.settings,a.settings_sha256)
    elif a.phase=='worker':result=worker(a.config,a.sha256)
    else:result=supervise(a.config,a.sha256)
    print(json.dumps(result))
    return 0 if a.phase in ('compile','worker') or result.get('terminal_provider_commit') and result.get('child_returncode')==0 else 2


if __name__=='__main__':raise SystemExit(main())
