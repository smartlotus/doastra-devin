"""Independent raw/applied/executed and same-round outcome audit."""
import hashlib
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.fixed_cadence_tail import config

def state_digest(arrays):
    h=hashlib.sha256()
    for name,value in sorted((k.removeprefix('late_physical__'),v) for k,v in arrays.items() if k.startswith('late_physical__')):
        h.update(name.encode());h.update(str(value.dtype).encode());h.update(repr(value.shape).encode());h.update(np.ascontiguousarray(value).tobytes())
    return h.hexdigest()

def raw_decision(cfg,rows):
    table={v:{r['model']:bool(r['success']) for r in rows if r['variant']==v} for v in cfg['variants']}
    reference=table['original'];changed=reference!=cfg['prior_pattern']
    if changed:label='same_round_reference_changed'
    else:
        successes=table['repeat_fifth']
        rescue=successes['candidate_6101'] and not reference['candidate_6101']
        loss=any(reference[m] and not successes[m] for m in cfg['models'])
        label='fixed_cadence_tail_local_signal' if rescue and not loss else 'fixed_cadence_tail_not_established'
    return {'reading':label,'rule':cfg['reading_rules'][label],'successes':table}

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN
    state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run):raise ValueError('N22 not complete/released')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256']:raise ValueError('parent result SHA')
    stage=state['stages']['evaluation']
    if common.sha256_file(Path(stage['run'])/'RESULT.json')!=stage['sha256']:raise ValueError('evaluation SHA')
    result=common.read_json(run/'RESULT.json');rows=[];proofs={}
    source=common.episode_unit(cfg['source']['source_run'],'relabel',cfg['source']['source_key'])[1]
    for model in cfg['models']:
        for variant in cfg['variants']:
            key=model+'|'+variant;row,a=common.episode_unit(run/'evaluation','evaluation',key)
            steps=a['captured_replan_steps'];raw=a['raw_predicted_chunks'];applied=a['captured_predicted_chunks'];actions=a['action_xy']
            if raw.shape!=applied.shape or raw.shape!=(len(steps),6,2):raise ValueError('chunk shapes')
            if not np.array_equal(steps,np.arange(0,len(actions),6)):raise ValueError('replan cadence not six')
            expected=raw.copy();mask=steps>=600
            if variant=='repeat_fifth':expected[mask,5]=raw[mask,4]
            if not np.array_equal(expected,applied):raise ValueError('invalid raw/applied transform')
            max_error=0.;changed=0
            for i,s in enumerate(steps):
                s=int(s);end=min(s+6,len(actions));n=end-s
                delta=np.abs(applied[i,:n]-actions[s:end]);max_error=max(max_error,float(delta.max()))
                if variant=='repeat_fifth' and s>=600 and n==6 and not np.array_equal(raw[i,5],applied[i,5]):changed+=1
            if max_error>1e-6:raise ValueError('applied chunk does not reconstruct actions')
            if not np.array_equal(actions[:600],source['action_xy'][:600]):raise ValueError('prefix actions')
            for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                if not np.allclose(a[field][:601],source[field][:601],atol=1e-8,rtol=0):raise ValueError('prefix dynamics: '+field)
            if state_digest(a)!=cfg['late_state_sha256'] or row['late_state_sha256']!=cfg['late_state_sha256']:raise ValueError('physical boundary SHA')
            if row['endpoint_sha256']!=cfg['endpoints'][model]['endpoint_sha256']:raise ValueError('endpoint receipt')
            checkpoint=common.read_json(Path(cfg['endpoints'][model]['run'])/'CHECKPOINT.json')['current']
            if checkpoint['sha256']!=row['endpoint_sha256']:raise ValueError('endpoint pointer')
            receipts=row['camera_receipts']
            if len(receipts)!=len(steps) or [{c:v['sha256'] for c,v in f.items()} for f in receipts[100]]!=cfg['late_camera_sha256']:raise ValueError('served camera boundary')
            for frames in receipts:
                for f in frames:
                    for info in f.values():
                        if not info['healthy'] or info['std']<cfg['camera_health']['min_std_uint8'] or info['zero_fraction']>cfg['camera_health']['max_zero_fraction']:raise ValueError('unhealthy camera')
            if len(a['dxy'])!=len(actions)+1 or row['steps']!=len(actions):raise ValueError('state/action indexing')
            completed=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5))
            if bool(len(completed))!=row['success'] or (len(completed) and int(completed[0])!=row['steps']):raise ValueError('termination mismatch')
            if row['policy_calls']!=len(steps)-100:raise ValueError('prefix/endpoint calls')
            proofs[key]={'endpoint_sha256':row['endpoint_sha256'],'raw_applied_transform_exact':True,
                'applied_executed_max_abs_error':max_error,'changed_executed_tail_commands':changed,
                'policy_calls':row['policy_calls'],'steps':row['steps'],'success':row['success'],
                'final_distance_mm':row['final_dxy']*1000,'final_yaw_deg':row['final_yaw_error_deg']}
            rows.append(row)
    reading=raw_decision(cfg,rows)
    if reading!=result['reading'] or len(rows)!=8:raise ValueError('registered eight-unit decision')
    ledger=common.read_json(run/'evaluation/budget_ledger.json')
    if ledger['cap_seconds']!=900 or ledger['spent_seconds']>900:raise ValueError('time cap changed/exceeded')
    for key in ('teacher_action_queries','new_reset_states','training_updates'):
        if result[key]!=0:raise ValueError('unexpected scientific query/state/training')
    report={'status':'PASS','run':str(run),'contract_digest':cfg['digest'],'episodes_verified':8,
        'reading':reading,'units':proofs,'budget':ledger,'teacher_action_queries':0,'new_reset_states':0,'training_updates':0,
        'encoder_protocol_sha256':cfg.get('encoder_protocol_sha256'),'encoder_weights_sha256':cfg.get('encoder_weights_sha256'),
        'scope':cfg['scope'],'limits':'one reused known development state; changes only the sixth command at unchanged cadence, but changes subsequent physical/observation trajectories; no matched-training inference'}
    out=common.ROOT/'reports/fixed_cadence_tail_20261012';common.write_json(out/'N22_RAW_AUDIT.json',report)
    lines=['# N22: fixed-cadence sixth-command substitution','','| Endpoint | Original H6 success | Repeat-fifth success | Original steps | Repeat steps |','|---|---|---|---:|---:|']
    for model in cfg['models']:
        a=proofs[model+'|original'];b=proofs[model+'|repeat_fifth']
        lines.append(f"| {model} | {a['success']} | {b['success']} | {a['steps']} | {b['steps']} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}.",'',
        f"Eight committed episodes; {ledger['spent_seconds']:.2f}/900 active seconds including loading and replay; zero training, teacher action queries, or fresh reset states.",'',
        '## Instrument validity','','The contract and transitive encoder inputs/weights, all four fixed endpoint identities, saved 600-action prefixes and dynamics, complete late physical state fingerprints, paired boundary camera windows and every served camera health receipt passed audit. Raw-to-applied transformations are independently reconstructed; all prefix commands and lanes 0–4 are unchanged, and only lane 5 after the boundary is repeated. Applied chunks reconstruct executed commands. Original-reference and substitution arms both replan every six steps. Prefix entries in raw_predicted_chunks are scripted saved actions; only entries from step 600 onward are actual endpoint predictions.','',
        '## Limits','','This is a one-state deployment diagnostic with contemporaneous references. The four actual endpoints include N20 controls with unplanned additional training. This experiment does not fix the learning comparison or justify selecting a separate best schedule for each seed. Known-state behavior is not independent confirmation, generalization, or novelty. The terminal repeated command is an intervention, never a new executed teacher label.','']
    (out/'N22_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print({'status':'PASS','reading':reading,'active_seconds':ledger['spent_seconds']});return report

if __name__=='__main__':audit()
