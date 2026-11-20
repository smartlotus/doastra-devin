"""Read-only N8 evidence audit and result report builder, outside its frozen compute closure."""
import argparse,csv,json
from collections import Counter
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research import lane_provenance
from research.baseline_stability import config,training
from research.fte_followup.recovery_validation import paired_effect

def verify_row(row,arrays,*,model,pool,entry):
    if row.get('model')!=model or row.get('pool')!=pool or row.get('reset_seed')!=entry['seed']:
        raise ValueError('raw row does not match registered unit')
    if row.get('initial_state_sha256')!=entry['initial_state_sha256'] or not row['valid']:
        raise ValueError('invalid or mismatched paired state')
    dxy=np.asarray(arrays['dxy'],dtype=float);yaw=np.asarray(arrays['yaw_error_deg'],dtype=float)
    actions=np.asarray(arrays['action_xy']);steps=int(row['steps'])
    if len(actions)!=steps or len(dxy)!=steps+1 or len(yaw)!=steps+1:
        raise ValueError('trajectory length does not match physical steps')
    if not np.isfinite(dxy).all() or not np.isfinite(yaw).all():raise ValueError('nonfinite truth trajectory')
    success=bool(dxy[-1]<=.015 and yaw[-1]<=5.)
    if success!=row['success']:raise ValueError('success disagrees with final physical truth')
    if not np.isclose(row['final_dxy'],dxy[-1]) or not np.isclose(row['final_yaw_error_deg'],yaw[-1]):
        raise ValueError('final row differs from arrays')
    if not lane_provenance.reconcile(arrays)['matches']:raise ValueError('generated-lane provenance mismatch')
    stage=common.classify_failure_stage([{'dxy':float(d),'yaw_error_deg':float(y)} for d,y in zip(dxy,yaw)],
                                        contact_flags=arrays['ee_block_contact'])['stage']
    if stage!=row['stage']:raise ValueError('failure stage inconsistent with trajectory')
    return {'initial_dxy_m':float(dxy[0]),'initial_yaw_deg':float(yaw[0]),'min_dxy_m':float(dxy.min()),
            'min_yaw_deg':float(yaw.min()),'action_chunk_calls':len(arrays['captured_replan_steps']),
            'ever_contact':bool(np.asarray(arrays['ee_block_contact']).any())}

def audit(run=None):
    run=Path(run or config.RUN);cfg=config.load();state=common.read_json(run/'PIPELINE_STATE.json')
    if run.resolve()!=config.RUN.resolve():raise ValueError('analysis binds the exact N8 run')
    if state['status']!='COMPLETE' or common.owner_alive(run):raise ValueError('N8 not terminal; do not read partial data as completed result')
    config.validate(cfg)
    if set(state['stages'])!={'audit','train_6101','train_6102','evaluation'}:raise ValueError('N8 stage coverage incomplete')
    published=common.read_json(run/'RESULT.json')
    if published['contract_digest']!=cfg['digest'] or state['contract_digest']!=cfg['digest']:raise ValueError('parent contract identity mismatch')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256']:raise ValueError('parent result drift')
    for name,item in state['stages'].items():
        if item['status']!='COMPLETE' or common.sha256_file(Path(item['run'])/'RESULT.json')!=item['sha256']:
            raise ValueError('stage completion receipt drift: '+name)
    endpoints={}
    for seed in cfg['seeds']:
        child=run/'training'/f'seeded_{seed}';saved,pointer=training.load_checkpoint(child)
        result=common.read_json(child/'RESULT.json')
        expected=f"{cfg['digest']}|uniform_seeded|{seed}"
        if saved['identity']!=expected or saved['step']!=cfg['train']['updates'] or pointer['sha256']!=result['endpoint_sha256']:
            raise ValueError('fixed complete training endpoint mismatch')
        endpoints[str(seed)]={'step':saved['step'],'checkpoint_sha256':pointer['sha256']}
    rows={};flat=[];summary={};evaluation=run/'evaluation'
    files=list((evaluation/'units/evaluation').glob('*.json'))
    if len(files)!=cfg['episodes']:raise ValueError('raw count does not match registered total')
    for model in cfg['models']:
        for pool,item in cfg['pools'].items():
            label=f'{model}|{pool}';values=[];characteristics=[]
            for entry in item['resets']:
                key=f'{model}|{pool}|{entry["seed"]}';saved=common.episode_unit(evaluation,'evaluation',key)
                if saved is None:raise ValueError('raw unit missing: '+key)
                row,arrays=saved;stats=verify_row(row,arrays,model=model,pool=pool,entry=entry)
                values.append(row);characteristics.append(stats)
                flat.append({'model':model,'pool':pool,'reset_seed':entry['seed'],'success':int(row['success']),
                             'stage':row['stage'],'steps':row['steps'],'final_dxy_m':row['final_dxy'],
                             'final_yaw_deg':row['final_yaw_error_deg'],'wall_s':row['wall_s'],**stats})
            rows[label]=values
            summary[label]={'count':len(values),'successes':sum(r['success'] for r in values),'invalid':0,
                'failures':dict(Counter(r['stage'] for r in values if not r['success'])),
                'ever_contact_count':sum(c['ever_contact'] for c in characteristics),
                'reached_near_count':sum(r['reached_near'] for r in values),'closed_angle_count':sum(r['closed_angle'] for r in values),
                'mean_chunk_calls':float(np.mean([c['action_chunk_calls'] for c in characteristics])),
                'mean_wall_s':float(np.mean([r['wall_s'] for r in values])),
                'mean_initial_dxy_m':float(np.mean([c['initial_dxy_m'] for c in characteristics])),
                'mean_initial_yaw_deg':float(np.mean([c['initial_yaw_deg'] for c in characteristics]))}
            old=published['summary'][label]
            if old['count']!=len(values) or old['successes']!=summary[label]['successes']:raise ValueError('raw aggregate disagrees with published result')
    contrasts={f'{s}|{p}':paired_effect(rows[f'old_{s}|{p}'],rows[f'seeded_{s}|{p}']) for s in cfg['seeds'] for p in cfg['pools']}
    reading=config.decide(cfg,summary)
    if reading!=published['reading']:raise ValueError('registered reading differs from raw reconstruction')
    budgets={}
    for name,cap in [('audit',cfg['caps_hours']['audit']),('training/seeded_6101',cfg['caps_hours']['train_each']),
                     ('training/seeded_6102',cfg['caps_hours']['train_each']),('evaluation',cfg['caps_hours']['evaluation'])]:
        ledger=common.read_json(run/name/'budget_ledger.json')
        if ledger['cap_seconds']!=cap*3600 or not 0<=ledger['spent_seconds']<=ledger['cap_seconds']:
            raise ValueError('budget identity/compliance failure: '+name)
        budgets[name]=ledger
    report={'status':'PASS','contract_digest':cfg['digest'],'episodes_verified':len(flat),'summary':summary,
            'contrasts':contrasts,'reading':reading,'endpoints':endpoints,'budgets':budgets,
            'source_run':str(run),'scientific_scope':cfg['scope'],'new_experiments':0,
            'postprocessor_sha256':common.sha256_file(__file__)}
    return report,flat

def write_report(report,flat,destination):
    destination=Path(destination);destination.resolve().relative_to(common.ROOT.resolve());destination.mkdir(parents=True,exist_ok=True)
    common.write_json(destination/'N8_INDEPENDENT_AUDIT.json',report)
    with (destination/'N8_EPISODES.csv').open('w',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# N8: seeded baseline calibration across retained pools','',
           'This report rechecks complete committed raw trajectories. It does not execute a new experiment.',
           'The ordinary dense supervised heads were initialized with explicit Python/NumPy/Torch/CUDA seeds,',
           'and evaluated in H6 on the first ten sorted seeds from each retained pool. No success labels selected the states.','',
           '| Model | Pool | Successes /10 | Contact /10 | Near goal /10 | Mean calls | Mean episode s | Failures |',
           '|---|---|---:|---:|---:|---:|---:|---|']
    for key,value in report['summary'].items():
        model,pool=key.split('|');lines.append(f"| {model} | {pool} | {value['successes']} | {value['ever_contact_count']} | {value['reached_near_count']} | {value['mean_chunk_calls']:.1f} | {value['mean_wall_s']:.2f} | {json.dumps(value['failures'])} |")
    lines+=['','## Registered reading','',f"**{report['reading']['reading']}**. {report['reading']['rule']}",
            '', '## Same-pool paired changes: seeded minus old endpoint','',
            '| Seed / pool | Change pp | Paired bootstrap 95% interval pp | Exact McNemar p |', '|---|---:|---|---:|']
    for name,value in report['contrasts'].items():
        lines.append(f"| {name} | {value['difference_pp']:+.1f} | {value['paired_bootstrap_95_percent_interval_pp']} | {value['exact_two_sided_mcnemar_p']:.6f} |")
    lines+=['','## Scope and limits','',
        'A small calibration threshold is not a new-method result or independent confirmation. The pools are reused',
        'development data and two optimizer seeds are two trained models. Explicit seeding does not retroactively',
        'isolate initialization as the cause of F4 failure. Offline supervised error is not closed-loop competence.',
        'Generated chunks and final physical success were independently rechecked for every committed episode.',
        'Any next spend must target a remaining behavior failure with a new bounded contract; this analysis does not',
        'automatically expand an exhausted budget or reopen a closed loss recipe.','']
    (destination/'N8_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')

def main(argv=None):
    parser=argparse.ArgumentParser();parser.add_argument('--out',default=str(common.ROOT/'reports/baseline_stability_20261011'))
    args=parser.parse_args(argv);report,flat=audit();write_report(report,flat,args.out)
    print(json.dumps({'status':'PASS','episodes_verified':report['episodes_verified'],'reading':report['reading']},ensure_ascii=False))
    return 0

if __name__=='__main__':raise SystemExit(main())
