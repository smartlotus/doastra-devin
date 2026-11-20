"""C010: successful-parent replay versus ordinary anchors at equal corrective dose."""
from pathlib import Path
from copy import deepcopy
import argparse,json
import numpy as np
from research.skill_recovery import common,cycle_control,teacher_feature_bridge as bridge
from research.multiroot_correction import config,data,models,training,evaluation,selection,codec,storage,control
from research.multiroot_correction.runtime import Paused,Exhausted,state
from research import cohort_completion as original,retention_parent as parent,supplement_schedule as prior
from research.student636_points_run import make_encoder,release_encoder,window
from research.rotation_reference.runner import arrays_digest
from research.coupled_learning import training as n30

ROOT=common.ROOT;PLAN=ROOT/'plans/20261016_retention_replay';RUN=ROOT/'runs/retention_replay_20261016'
PREPARED=PLAN/'CONTRACT_PREPARED.json';FROZEN=PLAN/'CONTRACT_FROZEN.json'
TASK='C010-parent-retention-replay';LABEL='父成功轨迹保持回放'
REVIEW='webhelp/chatgpt_review/c010_retention_replay_review_20261016_v1'
CAPS=dict(optimizer_attempts=400,conditioning_windows=8,proxy_heads=4,proxy_windows=4020,live_controls=260,live_substeps=13000,
    student_calls=44,native_restores=4,backends=10,encoder_loads=6,rendered_pairs=264,resets=0,expert_attempts=0)
PHASE_SECONDS=dict(features=120,training=480,retention=600)
PHASE_CAPS=dict(features=dict(conditioning_windows=8,proxy_heads=4,proxy_windows=4020),training=dict(optimizer_attempts=400),retention=dict(live_controls=260,student_calls=44))

def parent_queries():
    key='retention|parent_6102|20292018';chunks,_=data.joined(parent.RUN,key,common.read_json(parent.FROZEN));out=[]
    for row in chunks:
        if row['controls']!=6:continue
        q,a=common.episode_unit(parent.RUN,'queries',row['query_key'])
        cr,ca=common.episode_unit(parent.RUN,'roll_chunks',key+'|chunk|'+str(row['start_step']))
        if q['step']!=row['start_step'] or not np.array_equal(a['prediction'],ca['action_xy']):raise ValueError('parent memory must be six actually executed actions')
        out.append(dict(key=row['query_key'],step=q['step'],query_row=q,raw=a,chunk_key=key+'|chunk|'+str(row['start_step'])))
    if [v['step'] for v in out]!=list(range(870,918,6)):raise ValueError('exact eight full H6 parent windows required')
    return out

def prepare():
    if PREPARED.exists() or FROZEN.exists():raise ValueError('retain C010 identity')
    old=common.read_json(prior.FROZEN);review=common.read_json(PLAN/'CONTRACT_REVIEW_V2.json')
    inputs=dict(old['inputs']);inputs.update(review['inputs'])
    def pin(p):
        p=Path(p);p=p if p.is_absolute() else ROOT/p
        inputs[p.relative_to(ROOT).as_posix()]=common.sha256_file(p)
    for n in [prior.FROZEN,PLAN/'PROTOCOL_V2.md',PLAN/'CONTRACT_REVIEW_V2.json',ROOT/REVIEW/'response.md',ROOT/REVIEW/'LOCAL_REVIEW.md']:
        pin(n)
    for q in parent_queries():
        for stage,key in [('queries',q['key']),('roll_chunks',q['chunk_key'])]:
            for p in original.unit_files(parent.RUN,stage,key):pin(p)
    for model in ('control_6102','candidate_6102'):
        folder=prior.RUN/'training'/model;pointer=common.read_json(folder/'CHECKPOINT.json')['current']
        for p in (folder/'RESULT.json',folder/'CHECKPOINT.json',folder/pointer['file']):pin(p)
    c=deepcopy(old);c.pop('digest');c.update(schema='C010-matched-dose-parent-replay-v1',status='PREPARED',execution_enabled=False,
        run=RUN.relative_to(ROOT).as_posix(),models=['control_6102','candidate_6102'],caps=CAPS,phase_caps=PHASE_CAPS,phase_seconds=PHASE_SECONDS,
        initial={'6102':old['initial']['6102']},seconds_cap=1200,optimizer_attempts_per_model=200,updates_per_model=200,
        alternate_supplement_seeds={'6102':506101},corrective_contexts=48,anchor_contexts=48,parent_replay_contexts=8,
        primary_estimand=review['primary'],exploratory=review['exploratory'],adjudication='After both real native870 outcomes; no corrective behavior or behavioral trade-off inference.',
        decision_rules='Intervention success/control failure: local replay-content benefit; both success: no unique parent-replay benefit; both fail or intervention alone fails: close. Any technical uncertainty closes without replacement.',
        inputs=inputs,scope='One known retention state, one existing supplementary stream, two dose-matched heads; corrective behavior UNKNOWN.',
        storage_planning=dict(estimated_required_free_bytes=1280*1024**2))
    names=set(old['sources'])|{'research/retention_replay.py','tests/test_retention_replay.py','operations/retention_replay/entry.ps1'}
    names.update(a+LABEL+b+'.bat' for a,b in [('发车',''),('暂停',''),('恢复',''),('监控',''),('查看','状态'),('检查','准备')])
    c['sources']={n:common.sha256_file(ROOT/n) for n in sorted(names)};c['digest']=config.digest(c);common.write_json(PREPARED,c)
    for n,h in c['sources'].items():
        p=PLAN/'source_snapshot'/n;p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes((ROOT/n).read_bytes())
        if common.sha256_file(p)!=h:raise ValueError('source snapshot drift')
    common.write_json(PLAN/'source_snapshot/MANIFEST.json',dict(contract_digest=c['digest'],sources=c['sources']));return c

def validate(c,execution=False):
    if c['digest']!=config.digest({k:v for k,v in c.items() if k!='digest'}):raise ValueError('C010 digest drift')
    fixed=dict(schema='C010-matched-dose-parent-replay-v1',run=RUN.relative_to(ROOT).as_posix(),models=['control_6102','candidate_6102'],
        caps=CAPS,phase_caps=PHASE_CAPS,phase_seconds=PHASE_SECONDS,seconds_cap=1200,updates_per_model=200,optimizer_attempts_per_model=200,
        initial_optimizer_steps=3600,final_optimizer_steps=3800,original_contexts=384,supplementary_contexts=96,
        corrective_contexts=48,anchor_contexts=48,parent_replay_contexts=8,alternate_supplement_seeds={'6102':506101},
        logical_storage_cap_bytes=512*1024**2,authorization_source='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016')
    if any(c.get(k)!=v for k,v in fixed.items()):raise ValueError('bounded C010 scope changed')
    for n,h in {**c['inputs'],**c['sources'],**c['native_resources'],**c['teacher_resources']}.items():
        if common.sha256_file(ROOT/n)!=h:raise ValueError('C010 input/source/resource drift: '+n)
    if execution and (not c['execution_enabled'] or c['status']!='FROZEN_EXECUTION_ENABLED'):raise ValueError('C010 disabled')
    return c

class Ledger(parent.Ledger):pass

def make_composer(corrective,record=None):
    cached={}
    def compose(z,y,old,angular,coupled,anchor,rng,cfg):
        import torch
        if not cached:
            cached.update({k:torch.as_tensor(v,device=z.device) if k in ('z','labels','masks') else v for k,v in corrective.items()})
        before=prior.state_digest(prior.four_state(rng)) if record else None
        bz,by,bm=n30.compose(z,y,old,angular,coupled,rng,cfg,'candidate')
        if bz.shape!=(384,266) or rng.supplement_cursor%96:raise ValueError('fixed384+48+48 sampler boundary required')
        uniforms=rng.supplement.random(96);order=rng.supplement.permutation(96);cursor=rng.supplement_cursor//2
        ci,_=selection.balanced_indices(cached['groups'],48,cursor,uniforms[:48],np.arange(48))
        ai,_=selection.balanced_indices(anchor['groups'],48,cursor,uniforms[48:],np.arange(48));rng.supplement_cursor+=96
        if record:
            record(dict(original_four_before_sha256=before,original_four_after_sha256=prior.state_digest(prior.four_state(rng)),
                original384_sha256=arrays_digest(dict(z=bz.detach().cpu().numpy(),labels=by.detach().cpu().numpy(),masks=bm.detach().cpu().numpy()))),
                dict(uniforms=uniforms,permutation=order,corrective_indices=ci,anchor_indices=ai))
        return tuple(torch.cat([a,torch.cat([cached[n][ci],anchor[n][ai]],dim=0)[order]],dim=0) for a,n in ((bz,'z'),(by,'labels'),(bm,'masks')))
    return compose

def extract_memory(c,ledger):
    done=common.episode_unit(ledger.run,'feature_pool','parent_replay')
    if done:
        if done[0]['contract_digest']!=c['digest']:raise ValueError('foreign memory pool')
        return done[1]
    ledger.phase('features');stats=bridge.ActionStats(common.read_json(c['historical_training']['action_stats']));encoder=None;values=[]
    try:
        for item in parent_queries():
            raw={n:item['raw'][n] for n in ('cam_top','cam_side','joint_state')};key='parent|'+str(item['step'])
            labels=stats.normalize(item['raw']['prediction']).astype(np.float32)
            identity=dict(contract_digest=c['digest'],source_key=item['key'],step=item['step'],input_sha256=arrays_digest(raw),
                source_checkpoint_sha256=c['initial']['6102']['sha256'],label_sha256=arrays_digest(dict(labels=labels)),source='successful_student_parent_self_replay')
            unit=common.episode_unit(ledger.run,'features',key)
            if unit is None:
                ledger.boundary()
                if encoder is None:ledger.reserve(backends=1,encoder_loads=1);encoder=make_encoder(ledger.run)
                ledger.begin_forward('features',key,'conditioning_windows',identity);z=np.asarray(encoder.conditioning(window(raw)),np.float32)
                if z.shape!=(266,) or not np.isfinite(z).all():raise ValueError('finite266feature required')
                common.episode_unit(ledger.run,'features',key,row=identity,arrays=dict(z=z,labels=labels,masks=np.ones((6,2),np.float32)))
                ledger.finish_forward();unit=common.episode_unit(ledger.run,'features',key)
            if any(unit[0].get(n)!=v for n,v in identity.items()) or not np.array_equal(unit[1]['labels'],labels):raise ValueError('memory identity changed')
            values.append(unit[1])
        pool={n:np.stack([x[n] for x in values]) for n in ('z','labels','masks')};pool['groups']=np.full(8,20292018,np.int64)
        common.episode_unit(ledger.run,'feature_pool','parent_replay',row=dict(contract_digest=c['digest'],contexts=8,source_roots=1,independent_confirmation=False,source='student_parent_self_replay'),arrays=pool)
        return pool
    finally:release_encoder(encoder)

def proxy(c,ledger,endpoints):
    import torch
    ledger.phase('features');cfg=c['historical_training'];_,pool=common.episode_unit(original.RUN,'feature_pool','correction')
    if len(pool['z'])!=1005:raise ValueError('fixed1005corrective windows')
    specs={'parent':(ROOT/c['initial']['6102']['run'],c['initial']['6102']['sha256'],3600),
        'C009_candidate':(prior.RUN/'training/candidate_6102',common.read_json(prior.RUN/'training/candidate_6102/RESULT.json')['endpoint_sha256'],3800)}
    specs.update({m:(ledger.run/'training'/m,r['endpoint_sha256'],3800) for m,r in endpoints.items()});rows={}
    for name,(folder,sha,steps) in specs.items():
        identity=dict(contract_digest=c['digest'],model=name,endpoint_sha256=sha,windows=1005,exploratory_only=True)
        unit=common.episode_unit(ledger.run,'proxies',name)
        if unit is None:
            saved,_=models.endpoint(folder,sha,steps);head=bridge.build_head(266,{'head':cfg['head']});head.load_state_dict(saved['head']);head.eval()
            ledger.boundary();ledger.reserve(proxy_windows=1005);ledger.begin_forward('proxies',name,'proxy_heads',identity)
            with torch.inference_mode():
                prediction=head(torch.as_tensor(pool['z']));labels=torch.as_tensor(pool['labels']);masks=torch.as_tensor(pool['masks'])
                raw=torch.nn.functional.smooth_l1_loss(prediction,labels,beta=cfg['train']['beta'],reduction='none')
                losses=((raw*masks).sum((1,2))/masks.sum((1,2))).numpy()
            if losses.shape!=(1005,) or not np.isfinite(losses).all():raise ValueError('invalid correction proxy')
            roots=np.unique(pool['groups']);means=np.asarray([losses[pool['groups']==root].mean() for root in roots])
            row=dict(identity,root_balanced_loss=float(means.mean()),independent_evaluation=False,corrective_behavior='UNKNOWN')
            common.episode_unit(ledger.run,'proxies',name,row=row,arrays=dict(prediction=prediction.numpy(),per_window_loss=losses,groups=pool['groups'],roots=roots,per_root_loss=means))
            ledger.finish_forward();unit=common.episode_unit(ledger.run,'proxies',name);del head
        if any(unit[0].get(k)!=v for k,v in identity.items()):raise ValueError('proxy identity changed')
        rows[name]=unit[0]
    return rows

def audit(c,ledger,rows):
    if set(rows)!=set(c['models']):raise ValueError('two terminal outcomes required')
    counts={}
    for stage in ('features','feature_pool','sampler_traces','proxies','rollouts','roll_chunks','queries','restore_observations'):
        paths=list((RUN/'units'/stage).glob('*.json'));counts[stage]=len(paths)
        for p in paths:
            r=common.read_json(p)
            if common.sha256_file(p.with_suffix('.npz'))!=r['arrays_sha256']:raise ValueError('saved unit checksum differs')
            if stage=='restore_observations' and r['row']['actual_input_sha256']!=r['row']['expected_input_sha256']:raise ValueError('strict restore differs')
    if counts['features']!=8 or counts['proxies']!=4 or counts['sampler_traces']!=400:raise ValueError('incomplete memory, sampling or proxy measurements')
    for model,row in rows.items():
        _,a=data.joined(RUN,row['case_key'],c);done=common.episode_unit(RUN,'rollouts',row['case_key'])
        data.validate_rollout(c,dict(key=row['case_key'],start_step=870,limit=1000,endpoint_sha256=row['endpoint_sha256']),*done)
        if not np.array_equal(a['integration'][0],evaluation.retained_packet(c)['integration']):raise ValueError('native entry differs')
    if any(ledger.state[n] for n in ('pending_live','pending_forward','pending_external','pending_restore_observation','unknown_restore_observations')):raise ValueError('unknown work remains')
    return dict(status='PASS_TWO_RETENTION_OUTCOMES_AND_EXPLORATORY_PROXIES',counts=counts)

def execute(c):
    validate(c,True)
    if control.read(RUN/'MANIFEST.json')!=dict(task=TASK,contract_digest=c['digest']):raise ValueError('exact C010 dispatch required')
    if (RUN/'RESULT.json').exists() or control.read(RUN/'PIPELINE_STATE.json').get('status') in ('COMPLETE','FAILED_TECHNICAL','BUDGET_EXHAUSTED'):raise ValueError('closed C010 retained')
    with common.worker_session(RUN,stage=TASK,device='cuda:0'):
        codec.anchor(RUN,c,force=True);ledger=Ledger(RUN,c)
        try:
            data.reconcile_live_index(ledger);ledger.reconcile()
            if ledger.state['pending_restore_observation'] or ledger.state['unknown_restore_observations']:raise original.UnknownObservation('unknown observation cannot replay')
            ledger.boundary();state(RUN,'RUNNING',c);memory=extract_memory(c,ledger)
            correction=common.episode_unit(original.RUN,'feature_pool','correction')[1]
            def record_sample(row,arrays):
                model=ledger.state['active_training_model'];step=ledger.state['model_attempts'][model];key=model+'|'+str(step)
                if common.episode_unit(RUN,'sampler_traces',key) is not None:raise ValueError('optimizer sampling trace cannot repeat')
                common.episode_unit(RUN,'sampler_traces',key,row=dict(row,contract_digest=c['digest'],model=model,update=step),arrays=arrays)
            endpoints=prior.train_all(c,ledger,candidate_pool=memory,compose_fn=make_composer(correction,record_sample))
            for model,info in endpoints.items():
                info.update(mixture=dict(original=384,corrective=48,anchor=48),corrective_exposures=9600,anchor_exposures=9600,
                    anchor_source='successful_student_parent_self_replay' if model.startswith('candidate_') else 'ordinary_replay',
                    candidate_pool_is_expert=False if model.startswith('candidate_') else None)
                common.write_json(RUN/'training'/model/'RESULT.json',info)
            rows=prior.measure(c,ledger,endpoints);proxies=proxy(c,ledger,endpoints)
            validate(c,True);ledger.boundary();saved=audit(c,ledger,rows);ledger.close();common.write_json(RUN/'SAVED_AUDIT.json',saved)
            common.write_json(RUN/'RESULT.json',dict(status='COMPLETE',contract_digest=c['digest'],training=endpoints,rows=rows,proxies=proxies,budget=ledger.state,
                corrective_behavior='UNKNOWN',behavioral_tradeoff='UNKNOWN',independent_confirmation=False,method_validity_established=False))
            state(RUN,'COMPLETE',c)
        except (Paused,Exhausted,storage.StorageLow) as exc:
            status='BUDGET_EXHAUSTED' if isinstance(exc,Exhausted) else 'PAUSED';state(RUN,status,c,reason=str(exc))
            common.write_json(RUN/('BUDGET_EXHAUSTED.json' if status=='BUDGET_EXHAUSTED' else 'PAUSE_REQUEST.json'),dict(reason=str(exc)))
        except BaseException as exc:
            original.record_failure(RUN,c,ledger.state.get('active_rollout') or 'worker',exc,'C010 technical closure');state(RUN,'FAILED_TECHNICAL',c,reason=str(exc));raise
        finally:
            if ledger.state['session_open']:ledger.close()

def snapshot():
    b=control.read(RUN/'budget_ledger.json');s=control.read(RUN/'PIPELINE_STATE.json');h=control.read(RUN/'heartbeat.json')
    return '\n'.join([LABEL+' — Q closes observation only',str(RUN),
        f"Status: {s.get('status','NOT_LAUNCHED')} | owner: {common.owner_alive(RUN)} | phase: {b.get('phase','--')} | model: {h.get('model','--')} | step/update: {h.get('episode_step',h.get('updates','--'))}",
        f"Activity: {b.get('spent_seconds',0):.2f}/1200s | actual live: {b.get('actual_live_controls',0)}",*[f"{n}: {b.get('used',{}).get(n,0)}/{v}" for n,v in CAPS.items()],'Reason: '+str(s.get('reason','--'))])

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','freeze','check','launch','resume','pause','worker','status','monitor']);p.add_argument('--once',action='store_true');a=p.parse_args(argv)
    if a.action=='prepare':print(prepare()['digest']);return
    if a.action in ('status','monitor'):
        if a.action=='status':print(snapshot())
        else:
            from research.p1_closeout import monitor
            monitor.snapshot=lambda _:snapshot();monitor.main(['--run',str(RUN)]+(['--once'] if a.once else []))
        return
    if a.action=='freeze':
        if FROZEN.exists():raise ValueError('frozen C010 retained')
        c=validate(common.read_json(PREPARED));c.update(status='FROZEN_EXECUTION_ENABLED',execution_enabled=True);c['digest']=config.digest({k:v for k,v in c.items() if k!='digest'});validate(c,True);common.write_json(FROZEN,c);print(c['digest']);return
    c=validate(common.read_json(FROZEN if FROZEN.exists() else PREPARED),a.action!='check')
    if a.action=='check':print(json.dumps(dict(status='PASS_STATIC_C010',digest=c['digest'])));return
    if a.action=='worker':execute(c);return
    if a.action=='pause':
        if not (RUN/'MANIFEST.json').exists() or (RUN/'RESULT.json').exists():raise ValueError('no unfinished C010')
        print(json.dumps(cycle_control.request_pause(RUN,note='manual C010 pause')));return
    print(json.dumps(control.dispatch(c,a.action,RUN,validator=validate,module='research.retention_replay',task=TASK)))
if __name__=='__main__':main()
