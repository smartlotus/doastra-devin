"""A2 branch-loop preparation; real native qualification remains pending.

Reuses the supplied native helpers and existing budget/codec. Never rewrites an
old checkpoint binding. A codec must accept the exact supplied spec binding.
Importing this module loads neither models nor the old native implementation.
"""
from dataclasses import asdict, dataclass
import importlib
import json
import os
from pathlib import Path
import time

import sequence_protocol as protocol


@dataclass
class Context:
    env: object
    mj: object
    codec: object
    policy: object
    prepare_history: object
    success: object
    stop_requested: object
    checkpoint: object
    ambient_rng_getter: object
    native_module: object = None
    feature_fields: tuple = ()
    previous_target: tuple | None = None
    native_previous_action_allowed: bool = False


def native_helpers(context):
    return context.native_module if context.native_module is not None else importlib.import_module('ab_a.a04_native_pairs')


def build_schedule(spec,saved_cut,arm,context):
    cut,meta,_=saved_cut
    protocol.require(protocol.identity(meta['queue'])==cut.queue_sha256
        and protocol.identity(meta['rng'])==cut.rng_sha256,'Original cut queue/RNG metadata differs')
    old = protocol.Plan(**dict(meta['queue']['old'],actions=tuple(tuple(x) for x in meta['queue']['old']['actions'])))
    new = protocol.Plan(**dict(meta['queue']['new'],actions=tuple(tuple(x) for x in meta['queue']['new']['actions'])))
    previous=context.previous_target
    if previous is None:
        features=dict(zip(context.feature_fields,meta['features'],strict=True))
        previous=(features['previous_action.x_m'],features['previous_action.y_m'])
    return protocol.build_schedule(run_id=spec['run_id'],expected_source_id=cut.slot.source_id,
        cut=cut.slot.control,old=old,new=new,arm=arm,shared_post_query_rng_sha256=cut.rng_sha256,
        previous=protocol.PreviousAction(cut.slot.source_id,cut.slot.control-1,tuple(previous)),
        native_previous_action_allowed=context.native_previous_action_allowed)


def marker(path,value):
    with path.open('x',encoding='utf8') as stream:
        json.dump(value,stream);stream.flush();os.fsync(stream.fileno())


def end_control(spec,saved_cut):
    requested={'qualification_controls_per_branch','qualification_end_control'} & set(spec)
    if spec.get('mode')=='A2_NATIVE_QUALIFICATION':
        cut=saved_cut[0].slot.control
        protocol.require(spec.get('qualification_controls_per_branch')==12
            and type(spec.get('qualification_end_control'))is int
            and spec['qualification_end_control']==cut+12<1000,'Qualification prefix must be exactly12 controls below native horizon')
        return cut+12
    protocol.require(not requested,'Formal mode cannot carry qualification truncation parameters')
    return 1000


def run_branch(spec,evidence,budget,saved_cut,arm,context):
    """Fresh branch only; shared cut query has already been paid."""
    protocol.name(spec['run_id']);protocol.require(arm in protocol.ARMS,'Unknown branch arm')
    end_control(spec,saved_cut)
    cut,_,_=saved_cut;protocol.name(cut.slot.cut_id)
    label=f'{cut.slot.cut_id}_{arm}';evidence=Path(evidence)
    marker(evidence/f'A2_STARTED_{label}.json',dict(run_id=spec['run_id'],binding=spec['binding'],
        cut_id=cut.slot.cut_id,arm=arm,automatic_replay=False,resume='EXPLICIT_CHECKPOINT_ONLY'))
    native=native_helpers(context)
    journal=native.Journal(evidence/f'A2_BRANCH_{label}.jsonl.gz')
    return _execute(spec,budget,saved_cut,arm,context,native,journal,label)


def resume_branch(spec,evidence,budget,saved_cut,arm,context,receipt):
    """Consume one complete checkpoint once, in a new journal segment.

    Restoring full native state is delegated to native_checkpoint.restore. It
    validates source bytes, cut/binding/schedule and cumulative budget first.
    An uncertain pending operation is never resumed or silently replayed.
    """
    import native_checkpoint as checkpoint_store
    protocol.name(spec['run_id']);protocol.require(arm in protocol.ARMS,'Unknown branch arm')
    end_control(spec,saved_cut)
    protocol.require(getattr(budget,'value',{}).get('pending') is None,'Uncertain pending operation cannot resume')
    cut,_,source=saved_cut;protocol.name(cut.slot.cut_id)
    schedule=build_schedule(spec,saved_cut,arm,context)
    evidence=Path(evidence);label=f'{cut.slot.cut_id}_{arm}'
    initial=json.loads((evidence/f'A2_STARTED_{label}.json').read_bytes())
    protocol.require(initial['run_id']==spec['run_id'] and initial['binding']==spec['binding']
        and initial['cut_id']==cut.slot.cut_id and initial['arm']==arm,'Original branch identity differs')
    receipt_path=Path(receipt['path'])
    protocol.require(receipt_path.stat().st_size==receipt['bytes'] and checkpoint_store.file_sha(receipt_path)==receipt['sha256'],
        'Resume checkpoint receipt hash differs')
    proof=json.loads(receipt_path.read_bytes())
    protocol.require(proof['run_id']==spec['run_id'] and proof['binding']==spec['binding']
        and proof['schedule_digest']==schedule.digest,'Resume branch schedule/arm identity differs')
    protocol.require(isinstance(receipt['sha256'],str) and len(receipt['sha256'])==64,'Resume checkpoint identity required')
    marker(evidence/f'A2_RESUMED_{receipt["sha256"]}.json',dict(run_id=spec['run_id'],binding=spec['binding'],
        arm=arm,schedule_digest=schedule.digest,checkpoint_sha256=receipt['sha256'],automatic_replay=False))
    native=native_helpers(context)
    journal=native.Journal(evidence/f'A2_RESUME_{label}_{receipt["sha256"]}.jsonl.gz')
    initial_counts=dict(budget.counts)
    try:
        restored=checkpoint_store.restore(receipt,spec=spec,expected_cut_identity=cut,expected_schedule_digest=schedule.digest,
            source_saved_cut=source,budget=budget,env=context.env,mj=context.mj,codec=context.codec,native=native)
    except Exception as error:
        terminal=dict(kind='terminal',run_id=spec['run_id'],arm=arm,status='TECHNICAL_UNKNOWN',
            reason='CHECKPOINT_RESTORE_FAILED:'+type(error).__name__+': '+str(error)[:500],
            cumulative_counts=dict(budget.counts),branch_costs={k:budget.counts[k]-initial_counts.get(k,0) for k in budget.counts},
            pending_budget_operation=getattr(budget,'value',{}).get('pending'),automatic_replay=False,native_qualified=False)
        journal.write(terminal);journal.close();return terminal
    return _execute(spec,budget,saved_cut,arm,context,native,journal,label,restored=restored,initial_counts=initial_counts)


def _execute(spec,budget,saved_cut,arm,context,native,journal,label,*,restored=None,initial_counts=None):
    cut,meta,path=saved_cut
    limit=end_control(spec,saved_cut)
    current = rng = plan = schedule = None
    committed = 0
    status, reason, checkpoint_receipt = 'TECHNICAL_UNKNOWN', 'NOT_STARTED', None
    start_counts = dict(budget.counts) if initial_counts is None else initial_counts
    started = time.monotonic()

    def checkpoint_if_stopped():
        nonlocal checkpoint_receipt
        if not context.stop_requested(spec['run_id']):
            return False
        protocol.require(current is not None and plan is not None and schedule is not None,
                         'Complete restored state required before checkpoint')
        protocol.require(getattr(budget,'value',{}).get('pending') is None,
                         'An uncertain reserved operation cannot be checkpointed as committed')
        protocol.require(callable(context.checkpoint) and callable(context.ambient_rng_getter),
                         'Complete checkpoint callback and ambient RNG getter required')
        checkpoint_receipt = context.checkpoint(run_id=spec['run_id'],binding=spec['binding'],
            cut_identity=cut,current=current,active_plan=plan,policy_rng=rng,
            ambient_rng_getter=context.ambient_rng_getter,budget_counts=dict(budget.counts),
            committed_controls=committed,schedule_digest=schedule.digest,
            env=context.env,mj=context.mj,codec=context.codec,source_saved_cut=path,
            next_absolute_control=current.current.control,next_query_control=plan.queried_at+6)
        protocol.require(isinstance(checkpoint_receipt,dict), 'Checkpoint callback must return explicit receipt')
        return True
    try:
        if restored is None:
            budget.guard()
            current, rng = native.restore_cut_state(spec,budget,context.env,context.mj,context.codec,saved_cut,label)
            protocol.require(current.current.control == cut.slot.control, 'Restored control differs')
            schedule = build_schedule(spec,saved_cut,arm,context)
            plan = native.PlanSpec(f'{label}:commitment',cut.slot.control,cut.slot.control,
                                   tuple(entry.action for entry in schedule.entries),cut.slot.source_id)
        else:
            current,rng,plan=restored.current,restored.policy_rng,restored.active_plan
            committed=restored.committed_controls
            schedule=build_schedule(spec,saved_cut,arm,context)
            protocol.require(restored.schedule_digest==schedule.digest and restored.next_absolute_control==current.current.control
                and restored.next_query_control==plan.queried_at+6 and current.current.control==cut.slot.control+committed,
                'Restored branch cursor differs')
            protocol.require(plan.source_id==cut.slot.source_id and len(plan.actions)==6,'Restored active plan differs')
            if current.current.control < cut.slot.control+6:
                protocol.require(tuple(tuple(x) for x in plan.actions)==tuple(e.action for e in schedule.entries)
                    and plan.queried_at==cut.slot.control,'Restored commitment content differs')
        journal.write(dict(kind='a2_restore',run_id=spec['run_id'],binding=spec['binding'],
            cut_id=cut.slot.cut_id,arm=arm,schedule_digest=schedule.digest,
            shared_post_query_rng_sha256=cut.rng_sha256,first_block=[asdict(e) for e in schedule.entries],
            interpretation='Explicit old-tail/cached-new-suffix treatment protocol'))
        while current.current.control < limit:
            control = current.current.control
            # Check immediately before both query and control; a STOP arriving
            # during a query captures its already-paid active plan and RNG.
            if checkpoint_if_stopped():
                status,reason='PAUSED','SCOPED_STOP_CHECKPOINT_CALLBACK_COMPLETED'
                break
            budget.guard()
            protocol.require(control <= plan.queried_at+6,'An absolute query opportunity was skipped')
            if control >= cut.slot.control+6 and control == plan.queried_at+6:
                protocol.require(protocol.query_due(schedule,control),'Query clock differs')
                budget.guard()
                plan = native.query(context.policy,current,cut.slot.source_id,rng,budget,label,context.prepare_history,journal)
                protocol.require(plan.queried_at == plan.available_at == control and len(plan.actions)==6
                                 and plan.source_id==cut.slot.source_id,'Continuation query identity differs')
            if checkpoint_if_stopped():
                status,reason='PAUSED','SCOPED_STOP_CHECKPOINT_CALLBACK_COMPLETED'
                break
            budget.guard()
            if control < cut.slot.control+6:
                entry=schedule.entries[control-cut.slot.control]
                journal.write(dict(kind='a2_selected_source',schedule_digest=schedule.digest,**asdict(entry)))
            else:
                journal.write(dict(kind='a2_selected_source',control=control,origin='continuation',
                    plan_id=plan.plan_id,source_id=plan.source_id,source_lane=plan.lane_at(control),queried_at=plan.queried_at))
            before=control
            current,_,terminal=native.step(context.env,context.mj,context.codec,current,plan,'branch_controls',
                                           budget,label,context.success,journal)
            advanced=current.current.control-before
            protocol.require(advanced in (0,1),'Native helper advanced unexpected controls')
            if terminal=='SELECTED_ACTION_OUTSIDE_ENVELOPE':
                protocol.require(advanced==0,'Refusal executed a native control')
                status,reason='ENVELOPE_REFUSAL',terminal
                break
            protocol.require(advanced==1,'Native control was not committed')
            committed+=1
            if terminal:
                protocol.require(terminal in {'ORIGINAL_NATIVE_FULL_SUCCESS','NATIVE_HORIZON'},'Unknown native terminal')
                protocol.require(terminal!='NATIVE_HORIZON' or current.current.control==1000,'Native horizon differs')
                status='SUCCESS' if terminal=='ORIGINAL_NATIVE_FULL_SUCCESS' else 'TIMEOUT'
                reason=terminal
                break
        else:
            status,reason=('QUALIFICATION_PREFIX_COMPLETE','ENGINEERING12_CONTROL_PREFIX') if limit<1000 else ('TIMEOUT','NATIVE_HORIZON')
    except Exception as error:
        status,reason='TECHNICAL_UNKNOWN',type(error).__name__+': '+str(error)[:600]
        # MatrixBudget.guard itself raises on STOP. Reconcile that boundary only
        # when no reserved operation is uncertain and a complete state exists.
        if (isinstance(error,getattr(native,'Boundary',())) and str(error)=='USER_STOP'
                and current is not None and plan is not None and schedule is not None
                and getattr(budget,'value',{}).get('pending') is None):
            try:
                if checkpoint_if_stopped():
                    status,reason='PAUSED','SCOPED_STOP_AT_NATIVE_BUDGET_GUARD'
            except Exception as checkpoint_error:
                reason='CHECKPOINT_FAILED:'+type(checkpoint_error).__name__+': '+str(checkpoint_error)[:500]
        if status=='TECHNICAL_UNKNOWN':
            journal.write(dict(kind='technical_unknown',reason=reason,automatic_replay=False))
    finally:
        rng_proof=dict(policy_rng_sha256=None,ambient_rng_sha256=None)
        try:
            if rng is not None:rng_proof['policy_rng_sha256']=protocol.identity(rng.bit_generator.state)
            if callable(context.ambient_rng_getter):rng_proof['ambient_rng_sha256']=protocol.identity(context.ambient_rng_getter())
            if spec.get('mode')=='A2_NATIVE_QUALIFICATION' and status in {'PAUSED','QUALIFICATION_PREFIX_COMPLETE'}:
                protocol.require(all(rng_proof.values()),'Complete qualification RNG fingerprints required')
        except Exception as error:
            status,reason='TECHNICAL_UNKNOWN','RNG_PROOF_FAILED:'+type(error).__name__+': '+str(error)[:300]
        terminal=dict(kind='terminal',run_id=spec['run_id'],arm=arm,status=status,reason=reason,
            committed_controls=committed,next_absolute_control=current.current.control if current is not None else None,
            schedule_digest=schedule.digest if schedule is not None else None,
            cumulative_counts=dict(budget.counts),branch_costs={k:budget.counts[k]-start_counts.get(k,0) for k in budget.counts},
            pending_budget_operation=getattr(budget,'value',{}).get('pending'),adapter_wall_seconds=time.monotonic()-started,
            checkpoint_receipt=checkpoint_receipt,automatic_replay=False,native_resume_loop_implemented=True,native_qualified=False,**rng_proof)
        journal.write(terminal)
        journal.close()
    return terminal
