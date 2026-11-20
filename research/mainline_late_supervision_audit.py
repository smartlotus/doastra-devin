"""Independent N15 qualification, matched-state and paired-outcome audit."""
import json
from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.baseline_stability import training as base
from research.late_supervision import config,data,training
from research.fte_followup.recovery_validation import paired_effect
from research import lane_provenance

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status'] not in ('COMPLETE','DATA_UNQUALIFIED') or common.owner_alive(run):raise ValueError('N15 has not ended')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256']:raise ValueError('N15 parent receipt drift')
    for name,item in state['stages'].items():
        if item['status']=='COMPLETE' and common.sha256_file(Path(item['run'])/'RESULT.json')!=item['sha256']:raise ValueError('N15 stage SHA drift')
    collected=common.read_json(run/'collection/RESULT.json');eligible=[]
    for entry in cfg['selection']:
        row,arrays=common.episode_unit(run/'collection','collection',str(entry['seed']))
        data.verify_collection_unit(cfg,run/'collection',row,arrays,entry)
        success=bool(arrays['dxy'][-1]<=.015 and arrays['yaw_error_deg'][-1]<=5)
        if success!=row['success']:raise ValueError('N15 collection physical success mismatch')
        eligible += [q for q in row['queries'] if q['eligible']]
    if data.qualify(cfg,collected['rows'])!=collected['qualified'] or len(eligible)!=collected['eligible_labels']:raise ValueError('N15 collection qualification mismatch')
    ledger=common.read_json(run/'collection/teacher_query_ledger.json')
    if ledger['cap_calls']!=cfg['max_teacher_calls'] or ledger['attempted_calls']>ledger['cap_calls']:raise ValueError('N15 teacher ceiling')
    stages={}
    for name,item in state['stages'].items():
        b=common.read_json(Path(item['run'])/'budget_ledger.json')
        cap=cfg['caps_hours']['train_each'] if name in cfg['models'] else cfg['caps_hours']['collect' if name=='collection' else name]
        if b['cap_seconds']!=cap*3600 or b['spent_seconds']>b['cap_seconds']:raise ValueError('N15 cumulative stage time ceiling')
        stages[name]=b
    out=common.ROOT/'reports/late_supervision_20261011';result=common.read_json(run/'RESULT.json')
    if state['status']=='DATA_UNQUALIFIED':
        report={'status':'PASS','scientific_reading':'DATA_UNQUALIFIED','eligible_labels':len(eligible),'budgets':stages,'teacher_queries':ledger,'training_updates':0}
        if any(name in state['stages'] for name in cfg['models']):raise ValueError('N15 trained despite unqualified data')
        common.write_json(out/'N15_RAW_AUDIT.json',report)
        (out/'N15_RESULT_REPORT.md').write_text('# N15: collection qualification stop\n\nThe two fixed reference recovery collections did not meet the registered success/eligible-target rule. All attempts are retained; no features, training or evaluation were admitted. No inference seeds, cases or budget were added.\n',encoding='utf-8')
        print(json.dumps(report));return report
    feature_result=common.read_json(run/'features/RESULT.json');feature_path=run/'features/FEATURES.npz'
    if common.sha256_file(feature_path)!=feature_result['feature_sha256']:raise ValueError('N15 feature cache SHA')
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    with np.load(feature_path,allow_pickle=False) as f:
        if len(f['z'])!=len(eligible):raise ValueError('N15 feature/label count')
        for i,q in enumerate(eligible):
            saved=common.episode_unit(run/'features','features',str(q['attempt']))
            if saved[0]['query_sha256']!=q['sha256'] or not np.array_equal(saved[1]['z'],f['z'][i]):raise ValueError('N15 feature input identity')
            with np.load(run/'collection'/q['file'],allow_pickle=False) as raw:
                if not np.array_equal(stats.normalize(raw['label']),f['labels'][i]):raise ValueError('N15 normalized label mismatch')
    endpoints={}
    for seed in cfg['seeds']:
        origin=cfg['initial'][str(seed)];source,ptr=base.load_checkpoint(origin['run'])
        if ptr['sha256']!=origin['sha256']:raise ValueError('N15 source endpoint mismatch')
        expected={'source_endpoint_sha256':ptr['sha256'],'head_sha256':training.state_digest(source['head']),'optimizer_sha256':training.state_digest(source['optimizer']),'source_step':source['step']}
        for arm in ('control','candidate'):
            name=f'{arm}_{seed}';child=run/'training'/name;r=common.read_json(child/'RESULT.json');payload,pointer=base.load_checkpoint(child)
            if common.read_json(child/'INITIALIZATION.json')!=expected or r['initialization']!=expected:raise ValueError('N15 matched model/optimizer initialization failure')
            if r['endpoint_sha256']!=pointer['sha256'] or payload['step']!=cfg['train']['updates'] or payload['identity']!=f"{cfg['digest']}|{arm}|{seed}":raise ValueError('N15 endpoint identity/update failure')
            endpoints[name]={'endpoint_sha256':pointer['sha256'],'updates':payload['step'],'late_normalized_mae':r['late_normalized_mae']}
    resets=common.read_json(run/'pool/RESULT.json')['resets'];pool_seeds={e['seed'] for e in resets}
    if len(pool_seeds)!=20 or any(not cfg['pool']['low']<=s<=cfg['pool']['high'] for s in pool_seeds):raise ValueError('N15 registered fresh pool identity')
    rows={};summary={}
    for model in cfg['models']:
        values=[]
        for entry in resets:
            row,arrays=common.episode_unit(run/'evaluation','evaluation',f'{model}|{entry["seed"]}')
            if row['initial_state_sha256']!=entry['initial_state_sha256'] or not lane_provenance.reconcile(arrays)['matches']:raise ValueError('N15 paired state/action drift')
            if not row['camera_health_all_valid'] or len(row['camera_receipts'])!=len(arrays['captured_replan_steps']):raise ValueError('N15 camera receipt count')
            for frames in row['camera_receipts']:
                for frame in frames:
                    for cam in frame.values():
                        if not cam['healthy'] or cam['std']<cfg['camera_health']['min_std_uint8'] or cam['zero_fraction']>cfg['camera_health']['max_zero_fraction']:raise ValueError('N15 served camera health')
            if bool(arrays['dxy'][-1]<=.015 and arrays['yaw_error_deg'][-1]<=5)!=row['success']:raise ValueError('N15 physical success predicate')
            values.append(row)
        rows[model]=values;summary[model]={'count':len(values),'successes':sum(r['success'] for r in values),'invalid':sum(not r['valid'] for r in values)}
    effects={str(s):paired_effect(rows[f'control_{s}'],rows[f'candidate_{s}'],bootstrap_seed=cfg['gate']['bootstrap_seed']) for s in cfg['seeds']}
    reading=config.decide(cfg,summary,effects)
    if reading!=result['reading'] or effects!=result['contrasts']:raise ValueError('N15 raw paired decision mismatch')
    report={'status':'PASS','episodes_verified':80,'reading':reading,'summary':summary,'contrasts':effects,'eligible_labels':len(eligible),'teacher_queries':ledger,'budgets':stages,
        'endpoints':endpoints,'fresh_pool_seeds':sorted(pool_seeds),'scope':cfg['scope'],'full_rgb_for_every_student_step':False}
    common.write_json(out/'N15_RAW_AUDIT.json',report)
    lines=['# N15: qualified late supervision versus matched continuation','','Two fixed reference recovery paths supplied real image/state/action targets. Four matched ordinary-loss continuations started from retained3000-update endpoints and ran1000 additional updates. Twenty fresh model-blind home states provided80 paired development episodes.','',
        '| Model | Successes /20 | Late normalized label MAE |','|---|---:|---:|']
    for name,v in summary.items():lines.append(f"| {name} | {v['successes']} | {endpoints[name]['late_normalized_mae']:.6f} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}."]
    for seed,v in effects.items():lines.append(f"Seed{seed}: candidate minus control {v['difference_pp']:+.2f}pp, paired bootstrap95% {v['paired_bootstrap_95_percent_interval_pp']}pp.")
    lines+=['','## Evidence and limits','',f"Eligible complete executed chunks: {len(eligible)}. Acquisition attempted calls: {ledger['attempted_calls']}/{ledger['cap_calls']}. Total stage active time: {sum(v['spent_seconds'] for v in stages.values()):.2f} seconds.",
        'Model and optimizer initial-state hashes match the same-seed source endpoints; all four fixed checkpoints, raw action provenance, camera receipts, labels and budget ceilings were audited. Conditioning features were extracted from genuine saved RGB/joint inputs under frozen source; this CPU audit checks feature identities and normalization but does not recompute the encoder forward. Student RGB is retained as hashes/statistics, not a complete pixel history.',
        'Acquisition cases were selected post-hoc from earlier recoverable failures. Fresh development evaluation is disjoint from those training cases but is not independent confirmation. Two optimizer seeds and this exact data mixture do not establish novelty or general transfer. Reduced offline error alone is not learned task success.',
        '', '## Next budget rule','', 'A signal permits a separately designed confirmation or mechanism ablation. Baseline-unqualified or no-signal results do not authorize more seeds, updates, mixture coefficients or episodes in this run. Retain the actual trajectories and diagnose before another spend.','']
    (out/'N15_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({k:report[k] for k in ('status','episodes_verified','reading','summary','eligible_labels')}));return report

if __name__=='__main__':audit()
