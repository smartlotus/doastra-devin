"""Single historical-prefix native live-control worker.

The native execute setup below preserves native_qualification_worker validation;
only its injected STOP/resume control is replaced. No cloud or credential API is
imported here. Parent owns transport, clean-exit acknowledgement and archival.
"""
import json
import math
from pathlib import Path
import re
import time

from qualification_process import publish, sha, require, read
from native_qualification_worker import external_stop

PROFILE='ab-a-next-native-live-post-query-v1'
LIMITS=dict(controls=12,physics_steps=600,resets=0,renders=14,restores=2,
    active_queries=1,shadow_queries=0,optimizer_updates=0,capture_controls=0,
    branch_controls=12,initial_controls=0)


def live_cut(spec):
    head = spec['live_control'].get('head', 6101)
    require(type(head) is int and head in (6101,6102), 'Exact historical live cut required')
    ordinal = head-6100
    root = f'a04-train-{ordinal:02d}'
    return dict(root_id=root, head=head, cut_id=root+'-t007', control=7, source_id=f'fte{head}')


class LiveController:
    """File-only control at the existing adapter's committed query boundary.

    Parent creates case/live_control, watches READY.json, then exclusively
    publishes STOP.json and later RESUME.json there. This directory is distinct
    from budget/global STOP locations, whose requests are never consumed here.
    """
    def __init__(self,payload,process_directory,*,clock=time.monotonic,sleep=time.sleep):
        self.payload=payload;self.spec=payload['spec'];self.stage=payload['stage']
        self.case=Path(payload['case_directory']);self.directory=self.case/'live_control'
        self.process=Path(process_directory);self.clock=clock;self.sleep=sleep
        self.live=self.spec['live_control'];self.armed=False
        require(self.stage in {'start','resume'} and self.live['profile']==PROFILE
            and re.fullmatch('[a-f0-9]{32}',self.live['trial'])
            and re.fullmatch('[a-f0-9]{64}',self.spec['binding'])
            and self.spec['mode']=='A2_NATIVE_QUALIFICATION'
            and self.spec['limits']==LIMITS
            and self.spec['qualification_controls_per_branch']==12
            and self.spec['qualification_end_control']==19
            and payload['unit']['cut']==live_cut(self.spec)
            and payload['unit']['arm']=='COMPLETE_NEW_PREFIX'
            and payload['unit']['mode']=='LIVE_POST_QUERY', 'Exact live engineering profile required')
        require(type(self.live['wait_seconds']) in (int,float)
            and math.isfinite(self.live['wait_seconds']) and 0<self.live['wait_seconds']<=180
            and type(self.spec['deadline_monotonic']) in (int,float)
            and math.isfinite(self.spec['deadline_monotonic']), 'Finite live wait required')
        require(self.directory.is_dir() and not self.directory.is_symlink()
            and self.directory.resolve().parent==self.case.resolve(), 'Isolated live control directory required')

    def value(self,command,**extra):
        return dict(profile=PROFILE,run_id=self.spec['run_id'],binding=self.spec['binding'],
            trial=self.live['trial'],command=command,**extra)

    def load(self,name):
        path=self.directory/name
        require(path.is_file() and not path.is_symlink() and path.stat().st_size<=4096,
            'Bounded regular live evidence required')
        return read(path)

    def user_stopped(self):
        return external_stop(self.spec,self.payload['budget_directory'])

    def ready(self):
        return self.value('READY',committed_controls=6,next_absolute_control=13,
            next_query_control=19,active_queries=1)

    def preflight(self):
        require(self.clock()<self.spec['deadline_monotonic'], 'Live worker deadline expired')
        require(not self.user_stopped(), 'User STOP blocks native work')
        if self.stage=='start':
            require(not any((self.directory/name).exists() for name in
                ('READY.json','STOP.json','RESUME.json')), 'Live start already used')
            require(self.payload['counts_before'].get('active_queries')==0,
                'Fresh single-query live budget required')
            return
        require(self.load('READY.json')==self.ready(), 'Original live boundary differs')
        require(self.load('STOP.json')==self.value('STOP'), 'Scoped live STOP differs')
        receipt=self.payload['receipt'];path=Path(receipt['path'])
        require(path.resolve().is_relative_to(self.case.resolve()) and not path.is_symlink()
            and path.is_file() and path.stat().st_size==receipt['bytes']<=64*1024
            and sha(path)==receipt['sha256'], 'Live checkpoint receipt differs')
        proof=read(path)
        require(proof['run_id']==self.spec['run_id'] and proof['binding']==self.spec['binding']
            and proof['committed_controls']==6 and proof['next_absolute_control']==13
            and proof['next_query_control']==19 and proof['active_plan']['queried_at']==13
            and proof['budget_counts']['active_queries']==1, 'Live checkpoint boundary differs')
        command=self.value('RESUME',checkpoint_sha256=receipt['sha256'],
            stop_sha256=sha(self.directory/'STOP.json'))
        require(self.load('RESUME.json')==command, 'Explicit live resume binding differs')
        publish(self.process/'EXPLICIT_LIVE_RESUME.json',dict(command=command,checkpoint=receipt,
            stop_retained=True,user_STOP_consumed=False,automatic_replay=False))

    def stopped(self,run_id,*,control,budget):
        require(run_id==self.spec['run_id'], 'STOP run identity differs')
        if self.user_stopped():return True
        if self.stage=='resume':return False
        queries=budget.counts['active_queries']-self.payload['counts_before']['active_queries']
        require(queries in (0,1), 'Unexpected live query count')
        if control!=13 or queries!=1:return False
        require(budget.value.get('pending') is None and budget.counts['controls']==6,
            'Live boundary is not completely committed')
        require(not self.armed, 'Live boundary invoked twice')
        self.armed=True
        publish(self.directory/'READY.json',self.ready())
        deadline=min(self.spec['deadline_monotonic'],self.clock()+self.live['wait_seconds'])
        while self.clock()<deadline:
            if self.user_stopped():return True
            if (self.directory/'STOP.json').exists():
                require(self.load('STOP.json')==self.value('STOP'), 'Scoped live STOP differs')
                return True
            self.sleep(min(.1,max(0,deadline-self.clock())))
        raise TimeoutError('Live STOP wait expired without a matching request')


def execute(payload,process_directory):
    controller=LiveController(payload,process_directory)
    controller.preflight()
    import os
    import sys
    import torch
    import mujoco
    import numpy as np
    from _shared import native_state as codec
    from _shared.native_policy import FTE6
    from _shared.serving import prepare_history
    from ab_a import a04_native_pairs as native
    from ab_a.a04_pair_data import CutIdentity,CutSlot,FEATURE_FIELDS
    from ab_a.a03_baseline_qualification import renderer_environment,ambient
    from historical_source_bridge import HistoricalSourceBridge,proof
    import native_branch_adapter as adapter
    from native_checkpoint import make_checkpoint

    spec=payload['spec'];unit=payload['unit'];stage=payload['stage'];case=Path(payload['case_directory'])
    budget_directory=Path(payload['budget_directory']);source=Path(payload['source_directory'])
    require(spec['mode']=='A2_NATIVE_QUALIFICATION' and stage in ('start','resume')
        and spec['qualification_controls_per_branch']==12 and spec['qualification_end_control']==unit['cut']['control']+12,
        'Exact bounded qualification segment required')
    require(mujoco.__version__=='3.3.7' and os.environ.get('MUJOCO_GL')=='egl'
        and sha(Path(mujoco.__file__).parent/'libmujoco.so.3.3.7')==spec['runtime']['mujoco_library_sha256']
        and sha(Path(spec['env_source'])/'env_gym_ee.py')==spec['runtime']['native_paths']['env']['sha256']
        and spec['device']=='cuda:0' and torch.cuda.is_available(),'Frozen native CUDA runtime differs')
    for relative,pin in spec['modules'].items():
        file=Path(spec['source_root'])/relative
        require(file.resolve().is_relative_to(Path(spec['source_root']).resolve()) and not file.is_symlink()
            and sha(file)==(pin if isinstance(pin,str) else pin['sha256']),'Runtime source identity differs')
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True);torch.backends.cudnn.benchmark=False
    sys.path.insert(0,spec['env_source'])
    from env_gym_ee import PushT
    from helper import check_xy_pose_match
    admission=spec['source_admission'];allowed,=[r for r in admission['cuts'] if r['cut_id']==unit['cut']['cut_id']]
    require(all(allowed[k]==v for k,v in unit['cut'].items()),'Source admission slot differs')
    meta=json.loads(proof(source/allowed['metadata']['name'],allowed['metadata']))
    proof(source/allowed['native']['name'],allowed['native'])
    ci=dict(meta['cut_identity']);ci['slot']=CutSlot(**ci['slot']);cut=CutIdentity(**ci)
    require(allowed['source_sha256']==spec['source_hashes'][str(allowed['head'])]==cut.source_sha256,
        'Frozen policy/source cut differs')
    head=allowed['head']
    require(spec['source_hashes'][str(head)]==spec['head_pins'][f'head_{head}.safetensors']['sha256'],'Policy head pin differs')
    policy=FTE6(spec['processors'],spec['heads'],spec['processor_pins'],spec['head_pins'],head,'cuda:0')
    budget=native.PairBudget(budget_directory,spec,resume=(budget_directory/'BUDGET.json').exists())
    bridge=HistoricalSourceBridge(native,source_directory=source,admission=admission)
    environment=renderer_environment(PushT,mujoco,spec['render_settings'])
    env=environment(spec['scene'],max_steps=1000)
    before={p.name for p in case.iterdir()}
    try:
        from OpenGL.GL import GL_RENDERER,GL_VENDOR,glGetString
        env.renderer._gl_context.make_current()
        vendor,renderer=((glGetString(k) or b'').decode() for k in (GL_VENDOR,GL_RENDERER))
        require('NVIDIA' in vendor,'Qualified NVIDIA EGL renderer unavailable')
        publish(process_directory/'RENDERER.json',dict(vendor=vendor,renderer=renderer))
        def success(current):
            return check_xy_pose_match(current.model,current.data,'T_sign_anchor','T_block_anchor',pos_tol=.015,yaw_tol_deg=5)[0]
        def stopped(run_id):
            return controller.stopped(run_id,control=env.current_step,budget=budget)
        context=adapter.Context(env=env,mj=mujoco,codec=codec,policy=policy,prepare_history=prepare_history,
            success=success,stop_requested=stopped,checkpoint=make_checkpoint(case/('checkpoint_'+stage),max_bytes=16*1024**2),
            ambient_rng_getter=ambient,native_module=bridge,feature_fields=FEATURE_FIELDS,
            native_previous_action_allowed=True)
        saved=(cut,meta,source/allowed['native']['name'])
        terminal=(adapter.run_branch(spec,case,budget,saved,unit['arm'],context) if stage=='start' else
            adapter.resume_branch(spec,case,budget,saved,unit['arm'],context,payload['receipt']))
        journal,=[p for p in case.iterdir() if p.name not in before and p.name.endswith('.jsonl.gz')]
        return dict(terminal=terminal,checkpoint_receipt=terminal.get('checkpoint_receipt'),budget_counts=dict(budget.counts),
            journal=dict(path=str(journal),bytes=journal.stat().st_size,sha256=sha(journal)),
            engineering_only=True,new_Y_labels=0,automatic_replay=False,native_qualified=False)
    finally:env.close()
