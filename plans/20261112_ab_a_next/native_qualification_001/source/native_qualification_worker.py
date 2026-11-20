"""Actual native segment entry, invoked only after the parent's OS/source gate.

This is engineering replay on two exposed historical cuts. It opens no new root,
trains no model and never converts its bounded prefix to a task outcome.
"""
import json
from pathlib import Path

from qualification_process import publish,sha,require,read


def external_stop(spec,budget_directory):
    for root in (Path(budget_directory),Path(spec['stop_root'])):
        for name in ('STOP','STOP.json'):
            path=root/name
            if not path.exists():continue
            if name=='STOP' or read(path).get('run_id') in (None,spec['run_id']):return True
    return False


def execute(payload,process_directory):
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
    require(not external_stop(spec,budget_directory),'User STOP blocks native work')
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
            require(run_id==spec['run_id'],'STOP run identity differs')
            if external_stop(spec,budget_directory):return True
            if stage!='start' or unit['mode']=='CONTINUOUS':return False
            relative=env.current_step-unit['cut']['control']
            threshold=3 if unit['mode']=='STOP_AFTER_3' else 6
            # The post-query STOP requires that the paid query already committed,
            # so it cannot trigger at the pre-query check at the same control.
            paid_query=budget.counts['active_queries']>payload['counts_before']['active_queries']
            triggered=relative==threshold and (unit['mode']=='STOP_AFTER_3' or paid_query)
            if triggered and not (case/'QUALIFICATION_STOP.json').exists():
                publish(case/'QUALIFICATION_STOP.json',dict(run_id=run_id,order=unit['order'],mode=unit['mode'],
                    control=env.current_step,source='PROSPECTIVE_ENGINEERING_STOP',budget_counts=dict(budget.counts)))
            return triggered
        if stage=='resume':
            stop=read(case/'QUALIFICATION_STOP.json')
            require(stop['run_id']==spec['run_id'] and stop['order']==unit['order'] and stop['mode']==unit['mode']
                    and stop['source']=='PROSPECTIVE_ENGINEERING_STOP','Original engineering pause identity differs')
            publish(process_directory/'EXPLICIT_RESUME.json',dict(checkpoint=payload['receipt'],qualification_stop=stop,
                user_STOP_consumed=False,automatic_replay=False))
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
