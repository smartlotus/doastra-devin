"""Prospective one-fixture diagnostic; importing/preparing never calls MuJoCo."""
from pathlib import Path
import argparse
import hashlib
import importlib.metadata
import io
import json
import math
import os
import signal
import sys
import tarfile
import time

import numpy as np

from research.matched_labeler.packet import decode, fingerprint
from research.pusht_pool_a160_20261021_v1.common import require, read, write

VERSION = 'pusht_saved_timing_native_diagnostic_20261021_v1'
EXPECTED = dict(model_constructors=1, data_constructors=2, renderer_constructors=1,
    technical_reset=1, forward_calls=4, engineering_restores=3, renders=12,
    live_controls=49, live_physics=2450)
API_LIMITS = dict(mj_step=2450, mj_forward=4, mj_resetDataKeyframe=1,
                  mj_step1=0, mj_step2=0, mj_resetData=0, mj_setState=0)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1024**2), b''): h.update(b)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    allow_nan=False).encode()).hexdigest()


def verify_platform_environment():
    require(sys.platform=='linux' and os.environ.get('MUJOCO_GL')=='osmesa' and
            os.environ.get('PYOPENGL_PLATFORM')=='osmesa',
            'Frozen Linux OSMesa environment variables required')


def verify_authorization(contract, authorization, now):
    require(contract['contract_id'] == digest({k:v for k,v in contract.items() if k!='contract_id'}),
            'Prospective contract content changed')
    require(authorization.get('status') == 'USER_AUTHORIZED' and
            authorization.get('contract_id') == contract['contract_id'] and
            bool(authorization.get('direct_human_authorization_reference')),
            'Exact new finite human resource authorization required')
    require(authorization.get('maximum_cpu_assignments') == 1 and
            authorization.get('maximum_gpu_assignments') == 0,
            'Only one new CPU assignment may be authorized')
    require(type(authorization.get('hard_deadline')) in (int,float) and
            math.isfinite(authorization['hard_deadline']) and now < authorization['hard_deadline']-210,
            'No time for diagnostic and closeout within the authorized lease')
    require(authorization.get('native_seconds') == 180 and
            authorization.get('maximum_lease_seconds') == 900 and
            authorization.get('maximum_shared_account_decrease_cu') == .5,
            'Authorized finite scope differs from the concrete proposal')


def contrast_verdict(comparisons, reference):
    """A reproduction success and the explanatory B contrast are separate claims."""
    byframe={v['frame']:v for v in comparisons}
    if set(byframe)!={0,1,49}:
        return 'INCOMPLETE_CONTRAST'
    for old in reference['comparisons']:
        current=byframe[old['frame']]
        if current.get('postforward_numeric')!=old['numeric']:
            return 'POSTFORWARD_CONTRAST_DIFFERS_FROM_PRIOR_FAILURE'
        for camera,value in old['cameras'].items():
            actual=current.get('postforward_rgb',{}).get(camera,{})
            if any(actual.get(k)!=value[k] for k in ('equal','differing_values','actual_sha256')):
                return 'POSTFORWARD_CONTRAST_DIFFERS_FROM_PRIOR_FAILURE'
    return 'PRIOR_FRAME0_AND_FRAME1_POSTFORWARD_CONTRAST_REPRODUCED'


class Ledger:
    """Finite reservation/call accounting compatible with the frozen World API."""
    def __init__(self, directory, deadline):
        self.path = Path(directory)/'NATIVE_LEDGER.json'
        self.deadline = deadline
        self.used = dict.fromkeys(EXPECTED, 0)
        self.api = dict.fromkeys(API_LIMITS, 0)
        self.confirmed = dict(live_controls=0, live_physics=0)
        self.completed_physics = dict(live=0,trial=0,replay=0)
        self.pending = None
        self.trial_pending = None
        self.persist()

    def tick(self):
        require(time.time() < self.deadline, 'Diagnostic wall deadline reached')

    def persist(self):
        write(self.path,dict(charged=self.used, public_api_calls=self.api,
              confirmed=self.confirmed,pending=self.pending,deadline=self.deadline),replace=True)

    def charge(self, key, count=1):
        self.tick()
        require(key in EXPECTED and type(count) is int and count>=0 and
                self.used[key]+count<=EXPECTED[key], 'Unregistered/excess native charge: '+key)
        self.used[key]+=count
        self.persist()

    def reserve(self, **counts):
        self.tick()
        require(self.pending is None and counts == dict(live_controls=1, live_physics=50),
                'Only one original live control transaction is permitted')
        for k,n in counts.items():
            require(self.used[k]+n<=EXPECTED[k], 'Native live cap reached')
        self.pending=dict(reserved=counts,confirmed=dict.fromkeys(counts,0))
        for k,n in counts.items(): self.used[k]+=n
        self.persist()

    def confirm_call(self,key,count=1):
        self.tick()
        require(self.pending is not None and key in self.pending['confirmed'] and
                type(count) is int and count>=0 and
                self.pending['confirmed'][key]+count<=self.pending['reserved'][key],
                'Native confirmation exceeds reservation')
        self.pending['confirmed'][key]+=count

    def commit(self):
        require(self.pending is not None and self.pending['reserved']==self.pending['confirmed'],
                'Incomplete native transaction')
        for k,n in self.pending['confirmed'].items(): self.confirmed[k]+=n
        self.pending=None
        self.persist()


class PublicCalls:
    """Public Python entry points only; no claim about internal C call counts."""
    def __init__(self, mj, ledger): self.mj,self.ledger,self.original=mj,ledger,{}
    def __enter__(self):
        for name in API_LIMITS:
            original=getattr(self.mj,name); self.original[name]=original
            def measured(*a,_name=name,_original=original,**kw):
                self.ledger.tick()
                require(self.ledger.api[_name]<API_LIMITS[_name], 'Public native API cap: '+_name)
                self.ledger.api[_name]+=1
                return _original(*a,**kw)
            setattr(self.mj,name,measured)
        return self
    def __exit__(self,*_):
        for name,original in self.original.items(): setattr(self.mj,name,original)
        self.ledger.persist()


def load_fixture(path, expected):
    require(path.stat().st_size<=64*1024**2 and sha(path)==expected, 'Frozen fixture size/SHA differs')
    with tarfile.open(path) as tf:
        def packet(stem):
            m=json.load(tf.extractfile(stem+'.json'))
            raw=tf.extractfile(stem+'.npz').read()
            require(hashlib.sha256(raw).hexdigest()==m['archive_sha256'], 'Fixture NPZ changed')
            with np.load(io.BytesIO(raw),allow_pickle=False) as z: arrays={k:z[k] for k in z.files}
            require(fingerprint(m['tree'],arrays)==m['fingerprint'], 'Fixture tree/arrays changed')
            return decode(m['tree'],arrays)
        initial=packet('unit_0_initial')
        trace=packet('unit_0_trajectory')
        require(len(trace['actions'])==49 and len(trace['states'])==50, 'Exact49action fixture required')
        frames={0:initial,1:packet('steps/unit_0_0001'),49:packet('steps/unit_0_0049')}
    return initial,trace,frames


def run(package, output, contract, authorization):
    """Foreground worker only. A separate future controller owns cloud lifecycle."""
    now=time.time();verify_authorization(contract,authorization,now)
    verify_platform_environment()
    require(not output.exists(), 'Immutable diagnostic output; never replay an opened attempt')
    # Refuse any drift before native imports/construction.
    for relative,expected in contract['package_inputs'].items():
        p=package/relative;p.resolve().relative_to(package.resolve())
        require(sha(p)==expected,'Frozen package input differs: '+relative)
    require(sha(Path(__file__))==contract['diagnostic_source_sha256'], 'Diagnostic worker source changed')
    env=read(package/'metadata/OLD_NATIVE_ENVIRONMENT.json')
    require(sys.version==env['python'] and all(importlib.metadata.version(k)==v
            for k,v in env['versions'].items()), 'Exact prior native environment required')
    initial,trace,frames=load_fixture(package/'qualification_fixture.tar',contract['fixture_sha256'])
    output.mkdir(parents=True)
    write(output/'OPENED.json',dict(contract_id=contract['contract_id'],pid=os.getpid(),
          started_wall=now,fixture_root=2036102999,scientific_roots=0,no_replay=True))
    deadline=min(now+180,authorization['hard_deadline']-210)
    ledger=Ledger(output,deadline)
    status,error,comparisons='INCOMPLETE',None,[]
    world=None
    def expired(*_): raise TimeoutError('Finite native diagnostic deadline')
    old_handler=signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,max(.001,deadline-time.time()))
    try:
        sys.path.insert(0,str(package))
        import mujoco as mj
        from pusht_r2.world import World
        from pusht_r2.rules import replay_errors
        require(sha(Path(mj.__file__).parent/'libmujoco.so.3.3.7')==env['mujoco_library_sha256'],
                'Exact MuJoCo library differs')
        with PublicCalls(mj,ledger):
            scene=dict(contract['world_config'],scene=str(package/'scene/human_env.xml'))
            world=World(scene,ledger)
            actual=world.reset(initial['packet']['seed'],initial['packet']['delta'],kind='technical_reset')
            require(np.array_equal(world.integration(world.live),initial['packet']['integration']) and
                    np.array_equal(world.model.body_pos,initial['packet']['model_body_pos']),
                    'Original technical fixture reset/integration differs')
            for index in range(50):
                if index:
                    actual=world.step(world.live,trace['actions'][index-1],'live');ledger.commit()
                numeric=replay_errors(trace['states'][index],actual)
                require(all(v['passed'] for v in numeric.values()), 'Original replay numeric differs at'+str(index))
                if index not in frames: continue
                frame=frames[index]
                a=world.images()
                comparison=dict(frame=index,original_numeric=numeric,original_rgb={camera:dict(
                    equal=bool(np.array_equal(a[camera],frame['pixels'][camera])),
                    differing_values=int(np.count_nonzero(a[camera]!=frame['pixels'][camera])),
                    actual_sha256=hashlib.sha256(a[camera].tobytes()).hexdigest(),
                    expected_sha256=hashlib.sha256(frame['pixels'][camera].tobytes()).hexdigest()) for camera in a})
                comparisons.append(comparison)
                require(all(v['equal'] for v in comparison['original_rgb'].values()),
                        'Original read-timing RGB differs at'+str(index))
                before=world.live.__getstate__()
                world.copy_live_to_trial(kind='engineering_restores')
                ledger.charge('forward_calls');mj.mj_forward(world.model,world.trial)
                comparison['postforward_numeric']=replay_errors(frame['state'],world.record(world.trial))
                b={}
                for camera in ('top','side'):
                    ledger.charge('renders');world.renderer.update_scene(world.trial,camera=camera+'_view')
                    image=world.renderer.render().copy();expected=frame['pixels']['cam_'+camera]
                    b['cam_'+camera]=dict(equal=bool(np.array_equal(image,expected)),
                        differing_values=int(np.count_nonzero(image!=expected)),
                        actual_sha256=hashlib.sha256(image.tobytes()).hexdigest())
                comparison['postforward_rgb']=b
                require(before==world.live.__getstate__(), 'Comparison branch mutated live history')
            require(ledger.used==EXPECTED and ledger.api==API_LIMITS and ledger.pending is None,
                    'Native scope/counters incomplete')
            status='FROZEN_TIMING_REPRODUCTION_PASS_NOT_COLLECTION_ADMISSION'
    except BaseException as exc:
        status='DIAGNOSTIC_FAILED_OR_INCOMPLETE';error=dict(type=type(exc).__name__,message=str(exc))
    finally:
        if world is not None:
            try:world.close()
            except BaseException as exc:
                status='DIAGNOSTIC_FAILED_OR_INCOMPLETE';error=dict(type=type(exc).__name__,message='Teardown:'+str(exc))
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,old_handler)
        ledger.persist()
        write(output/'RESULT.json',dict(status=status,error=error,contract_id=contract['contract_id'],
            comparisons=comparisons,native_charged=ledger.used,public_api_calls=ledger.api,
            mechanism_contrast=contrast_verdict(comparisons,contract['failed_comparison_reference']),
            pending=ledger.pending,scientific_roots=0,formal_updates=0,
            old_gate='FAIL_UNCHANGED',persistence='LOCAL_OUTPUT_ONLY',completed_wall=time.time()))
        write(output/'OWNER_EXIT.json',dict(pid=os.getpid(),contract_id=contract['contract_id'],
            status=status,exited_wall=time.time()))
    return status


def prepare(package, destination):
    require(not destination.exists(), 'Do not overwrite prospective contract')
    original=read(package/'ROUND2_CONTRACT.json')
    require(original['contract_id']==digest({k:v for k,v in original.items() if k!='contract_id'}),
            'Original frozen package contract content changed')
    paths=['qualification_fixture.tar','metadata/OLD_NATIVE_ENVIRONMENT.json']
    paths += [p.relative_to(package).as_posix() for p in (package/'pusht_r2').glob('*.py')]
    paths += [p.relative_to(package).as_posix() for p in (package/'scene').rglob('*') if p.is_file()]
    original_assets={a['path']:a['sha256'] for a in original['assets']}
    require(all(original_assets.get(p)==sha(package/p) for p in paths),
            'Prospective inputs differ from original frozen package assets')
    failed=read(Path(__file__).resolve().parents[2]/
        'reports/pusht_pool_a160_20261021_v1/attempt002/SOURCE_COMPATIBILITY.json')
    c=dict(status='PREPARED_NOT_AUTHORIZED_NOT_NATIVE_TESTED',version=VERSION,
        diagnostic_source_sha256=sha(Path(__file__)),fixture_sha256=sha(package/'qualification_fixture.tar'),
        package_inputs={p:sha(package/p) for p in sorted(paths)},
        original_pool_contract=original['contract_id'],failed_comparison_reference=failed,
        fixture_root=2036102999,frames=[0,1,49],native_caps=EXPECTED,public_api_caps=API_LIMITS,
        world_config={},cpu_assignments_proposed=1,max_lease_seconds_proposed=900,
        max_shared_account_decrease_cu_proposed=.5,native_wall_seconds=180,
        scientific_roots=0,formal_updates=0,old_gate='FAIL_UNCHANGED',
        lifecycle='No allocator/controller included. Existing exhausted allocation authority does not apply.')
    c['contract_id']=digest(c);write(destination,c);return c


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=['prepare','run'])
    p.add_argument('--package',type=Path,required=True)
    p.add_argument('--contract',type=Path,required=True)
    p.add_argument('--authorization',type=Path)
    p.add_argument('--output',type=Path)
    a=p.parse_args()
    if a.mode=='prepare': print(json.dumps(prepare(a.package,a.contract)));return
    require(a.authorization is not None and a.output is not None, 'Explicit authorization/output required')
    result=run(a.package,a.output,read(a.contract),read(a.authorization));print(result)
    if result!='FROZEN_TIMING_REPRODUCTION_PASS_NOT_COLLECTION_ADMISSION':raise SystemExit(1)


if __name__=='__main__':main()
