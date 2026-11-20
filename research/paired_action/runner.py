from pathlib import Path
from copy import deepcopy
import numpy as np
from research.skill_recovery import common,rollout
from .bank import bank as capture_bank
from research.banked_rotation.runner import PairServer
from research.fte_followup.recovery_validation import ResetGuard
from research.perception_lifecycle.probe import bound_release
from research.coupled_transfer.runner import WorkBudget
from research.angular_supervision.runtime import progress,Paused
from research.local_policy_edit.model import Server,Patch
from research.late_supervision.data import query_window
from research.rotation_reference.runner import arrays_digest,query_data
from research.shared_cut.runner import dedicated_backends
from research.action_effect.model import require_gpu,assert_cuda
from research.action_effect.data import progress_value
from research import lane_provenance

def proposal(cfg,run,cell,bank_unit):
    run=Path(run);saved=common.episode_unit(run,'proposals',cell['id'])
    if saved:return saved
    bank_row,bank_data=bank_unit;server=None
    try:
        require_gpu();server=Server(cfg,f"base_{cell['actor_seed']}",run,'cuda:0')
        assert_cuda(server.head);assert_cuda(server.teacher.policy)
        server.chunk(query_window(bank_data));t=server.trace[0]
        corrected,info=server.patch.apply(t['z'],t['base'],'ungated')
        arrays={'z':t['z'],'base':t['base'],'residual':corrected,'base_out':server.stats.unnormalize(t['base']).astype(np.float32),
                'residual_out':server.stats.unnormalize(corrected).astype(np.float32)}
        row={'contract_digest':cfg['digest'],'cell_id':cell['id'],'input_sha256':bank_row['input_sha256'],
             'physical_sha256':bank_row['physical_sha256'],'actor_seed':cell['actor_seed'],'base_sha256':cfg['base'][str(cell['actor_seed'])]['sha256'],
             'residual_info':info,'gpu':require_gpu()}
        return common.episode_unit(run,'proposals',cell['id'],row=row,arrays=arrays)
    finally:
        if server is not None:server.close()

def branch(cfg,run,cell,arm,budget,bank_unit,cached):
    from spatial.backend import RealBackend
    backend=None
    try:
        backend=RealBackend('cuda:0');source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
        cache_row,cache=cached
        class Fixed:
            calls=0
            def chunk(self,window):
                self.calls+=1
                if self.calls!=1 or arrays_digest(query_data(window))!=cache_row['input_sha256']:raise ValueError('common cached input/call mismatch')
                return cache[arm+'_out'].copy()
            def synchronize(self):pass
        static=Fixed()
        def forbidden():raise ValueError('teacher queries prohibited')
        pair=PairServer(cfg,run,cell,'student',source,backend,budget,bank_unit,forbidden,lambda:static)
        guard=ResetGuard(backend,cell['initial_state_sha256'])
        def callback(e):budget.tick();progress(run,'paired action: '+cell['id']+' '+arm,episode_step=e['step'],episodes_planned=cfg['episodes'])
        callback,capture=lane_provenance.instrument(callback)
        row,a=rollout.trajectory(guard,pair,condition=common.condition_for_cell('home'),reset_seed=cell['seed'],
            inference_seed=1000000+cell['seed'],mode='h6',horizon=6,executed_length=6,
            max_steps=cell['cut_step']+6,record_images=False,on_replan=callback)
        if not row['valid'] or not pair.cut or static.calls!=1:raise ValueError('paired branch invalid')
        a,proof=lane_provenance.finalize(capture,a)
        cut=cell['cut_step'];length=row['steps']-cut
        if not 1<=length<=6 or not np.array_equal(a['action_xy'][:cut],source['action_xy'][:cut]):raise ValueError('executed prefix/length mismatch')
        label=float(progress_value(a['dxy'][-1],a['yaw_error_deg'][-1])-progress_value(a['dxy'][cut],a['yaw_error_deg'][cut]))
        a.update({'initial_physical__'+k:v for k,v in guard.initial.items()})
        a.update({'cut_physical__'+k:v for k,v in pair.cut['physical'].items()})
        a.update(proposal_normalized=cache[arm],proposal_xy=cache[arm+'_out'],conditioning=cache['z'],
                 executed_mask=(np.arange(6)<length).astype(np.uint8))
        row.update(contract_digest=cfg['digest'],cell_id=cell['id'],arm=arm,cut_step=cut,continuation_controls=length,
            split=cell['split'],actor_seed=cell['actor_seed'],phase=cell['phase'],label=label,
            initial_state_sha256=guard.fingerprint,cut_physical_sha256=pair.cut['sha'],first_policy_input_sha256=pair.first_input_sha,
            camera_receipts=pair.receipts,provenance=proof,teacher_queries=0,optimizer_updates=0,online_model_forwards=0)
        return row,a
    finally:
        if backend is not None:bound_release(backend)

def execute(cfg,run,pause_after=None):
    run=Path(run)
    if pause_after is not None and not run.is_relative_to(common.ROOT/'.runtime'):raise ValueError('pause injection engineering only')
    budget=WorkBudget(run,.5);rows=[]
    try:
        with dedicated_backends() as identities:
            for index,cell in enumerate(cfg['cells']):
                budget.tick();bank_run=run/'banks'/cell['id'];unit=common.episode_unit(bank_run,'bank',cell['id'])
                if not unit:
                    budget.charge('bank_attempts',cfg['max_bank_attempts'])
                    one=deepcopy(cfg);one['cells']=[cell];capture_bank(one,bank_run)
                    unit=common.episode_unit(bank_run,'bank',cell['id'])
                cache=proposal(cfg,run,cell,unit)
                for arm in (cfg['arms'] if index%2==0 else list(reversed(cfg['arms']))):
                    key=cell['id']+'|'+arm;saved=common.episode_unit(run,'paired',key)
                    if saved:
                        row,a=saved
                        if row['contract_digest']!=cfg['digest'] or not lane_provenance.reconcile(a)['matches']:raise ValueError('committed pair drift')
                    else:
                        budget.charge('branch_attempts',cfg['max_branch_attempts'])
                        row,a=branch(cfg,run,cell,arm,budget,unit,cache)
                        common.episode_unit(run,'paired',key,row=row,arrays=a)
                    rows.append(row);progress(run,'paired action collection',episodes_done=len(rows),episodes_planned=cfg['episodes'])
                    if pause_after==len(rows):common.write_json(run/'STOP',{'reason':'native committed branch pause'})
                    budget.tick()
        result={'status':'COMPLETE','contract_digest':cfg['digest'],'episodes':len(rows),'rows':rows,
            'forward_attempts':common.read_json(run/'CALLS.json')['attempted'],'teacher_queries':0,'optimizer_updates':0,
            'scope':cfg['scope']}
        common.write_json(run/'RESULT.json',result);return result
    finally:
        # Preserve actual backend identities even when a STOP interrupts this visit.
        if 'identities' in locals():
            old=common.read_json(run/'GPU_RECEIPTS.json') if (run/'GPU_RECEIPTS.json').exists() else []
            common.write_json(run/'GPU_RECEIPTS.json',old+identities)
        budget.account()
