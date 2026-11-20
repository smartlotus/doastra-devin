from pathlib import Path
import hashlib
import numpy as np
from research.skill_recovery import common
from research.terminal_development import config
from research.fte_followup.recovery_validation import paired_effect
from research import lane_provenance

def physical_digest(a,prefix):
    h=hashlib.sha256()
    for name,v in sorted((k.removeprefix(prefix),v) for k,v in a.items() if k.startswith(prefix)):
        h.update(name.encode());h.update(str(v.dtype).encode());h.update(repr(v.shape).encode());h.update(np.ascontiguousarray(v).tobytes())
    return h.hexdigest()

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run):raise ValueError('N24 not complete and released')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256']:raise ValueError('parent result SHA')
    for name,item in state['stages'].items():
        if common.sha256_file(Path(item['run'])/'RESULT.json')!=item['sha256']:raise ValueError('stage SHA: '+name)
    pool=common.read_json(run/'pool/RESULT.json');accepted=pool['resets'];rejected=pool['rejected']
    if len(accepted)!=20 or pool['model_forwards']!=0:raise ValueError('pool not model blind/complete')
    attempts=sorted(accepted+rejected,key=lambda r:r['seed'])
    if [r['seed'] for r in attempts]!=list(range(cfg['pool']['low'],attempts[-1]['seed']+1)) or attempts[-1]['seed']>cfg['pool']['high']:raise ValueError('pool not first sequential probes')
    raw_accepted=[]
    for entry in attempts:
        row,a=common.episode_unit(run/'pool','resets',str(entry['seed']))
        if row!=entry or physical_digest(a,'initial_')!=row['initial_state_sha256']:raise ValueError('pool physical/receipt mismatch')
        valid=row['initial_dxy']>.015 and row['initial_yaw_error_deg']>5 and not row['block_ee_contact']
        if bool(valid)!=row['valid']:raise ValueError('model-independent reset rule mismatch')
        for c in ('cam_top','cam_side'):
            pixel=a[c]
            if hashlib.sha256(np.ascontiguousarray(pixel).tobytes()).hexdigest()!=row['camera_sha256'][c] or pixel.std()<cfg['camera_health']['min_std_uint8'] or (pixel==0).mean()>cfg['camera_health']['max_zero_fraction']:raise ValueError('pool camera validity')
        if valid:raw_accepted.append(row['seed'])
    if raw_accepted!=[r['seed'] for r in accepted]:raise ValueError('pool selection ordering')
    entries={r['seed']:r for r in accepted};rows={};summary={};evidence={}
    for model in cfg['models']:
        values=[]
        pointer=common.read_json(Path(cfg['endpoints'][model]['run'])/'CHECKPOINT.json')['current']
        if pointer['sha256']!=cfg['endpoints'][model]['endpoint_sha256']:raise ValueError('endpoint pointer drift')
        for entry in accepted:
            key=model+'|'+str(entry['seed']);row,a=common.episode_unit(run/'evaluation','evaluation',key)
            if row['endpoint_sha256']!=pointer['sha256'] or row['initial_state_sha256']!=entry['initial_state_sha256'] or physical_digest(a,'initial_physical__')!=entry['initial_state_sha256']:raise ValueError('evaluated endpoint/initial-state pairing')
            proof=lane_provenance.reconcile(a)
            if not proof['matches'] or not np.array_equal(a['captured_replan_steps'],np.arange(0,len(a['action_xy']),6)):raise ValueError('raw H6 action/cadence proof')
            receipts=row['camera_receipts']
            if len(receipts)!=len(a['captured_replan_steps']) or any({c:v['sha256'] for c,v in f.items()}!=entry['camera_sha256'] for f in receipts[0]):raise ValueError('initial input pixel pairing')
            for frames in receipts:
                for f in frames:
                    for info in f.values():
                        if not info['healthy'] or info['std']<cfg['camera_health']['min_std_uint8'] or info['zero_fraction']>cfg['camera_health']['max_zero_fraction']:raise ValueError('unhealthy served input')
            if row['steps']!=len(a['action_xy']) or len(a['dxy'])!=row['steps']+1:raise ValueError('state/action time indexing')
            successful=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5))
            if bool(len(successful))!=row['success'] or (len(successful) and int(successful[0])!=row['steps']):raise ValueError('physical success/termination')
            if not row['valid']:raise ValueError('invalid episode masked as policy failure')
            evidence[key]={'success':row['success'],'steps':row['steps'],'endpoint_sha256':row['endpoint_sha256'],
                'initial_state_sha256':row['initial_state_sha256'],'action_max_abs_error':proof['max_abs_error']}
            values.append(row)
        rows[model]=values;summary[model]={'count':20,'successes':sum(r['success'] for r in values),'invalid':0}
    effects={str(s):paired_effect(rows[f'control_{s}'],rows[f'candidate_{s}'],bootstrap_seed=7301) for s in cfg['seeds']}
    reading=config.decide(cfg,summary,effects);result=common.read_json(run/'RESULT.json')
    if reading!=result['reading'] or effects!=result['contrasts'] or result['episodes']!=80:raise ValueError('registered paired statistics mismatch')
    for m in cfg['models']:
        if result['summary'][m]['successes']!=summary[m]['successes']:raise ValueError('success aggregate mismatch')
    budgets={}
    for name,item in state['stages'].items():
        ledger=common.read_json(Path(item['run'])/'budget_ledger.json')
        if ledger['cap_seconds']!=cfg['caps_hours'][name]*3600 or ledger['spent_seconds']>ledger['cap_seconds']:raise ValueError('original cap changed/exceeded')
        budgets[name]=ledger
    if result['training_updates'] or result['teacher_action_queries']:raise ValueError('unexpected training/query')
    report={'status':'PASS','run':str(run),'contract_digest':cfg['digest'],'episodes_verified':80,
        'accepted_seeds':raw_accepted,'rejected_seeds':[r['seed'] for r in rejected],'summary':summary,
        'contrasts':effects,'reading':reading,'budgets':budgets,'units':evidence,'training_updates':0,'teacher_action_queries':0,
        'freshness':cfg['freshness']['status'],'scope':cfg['scope']}
    out=common.ROOT/'reports/terminal_development_20261012';common.write_json(out/'N24_RAW_AUDIT.json',report)
    lines=['# N24: development transfer of matched terminal supervision','','Twenty new valid home reset states were selected in fixed increasing-seed order without model forwards. Four unchanged N23 comparison endpoints were evaluated from full resets under original H6, with no teacher action sampling or new training.','','| Seed | Full-window control | Masked candidate | Paired difference (pp) | Paired bootstrap 95% interval (pp) |','|---|---:|---:|---:|---|']
    for seed in cfg['seeds']:
        e=effects[str(seed)];ci=e['paired_bootstrap_95_percent_interval_pp']
        lines.append(f"| {seed} | {summary[f'control_{seed}']['successes']}/20 | {summary[f'candidate_{seed}']['successes']}/20 | {e['difference_pp']:+.1f} | [{ci[0]:+.1f}, {ci[1]:+.1f}] |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}.",'',f"Total registered stage-active time: {sum(b['spent_seconds'] for b in budgets.values()):.2f}/1320 seconds. Eighty valid committed episodes; no additional training updates or teacher action queries. Fresh reset probes are evaluation work, not new demonstrations.",'',
        '## Validity and limits','','All reset and endpoint file identities, complete initial physical state/camera pairing across four models, healthy serving receipts, raw H6 action provenance, physical termination rules, original time ceilings and paired statistics passed independent audit. The N15 reserved interval was never executed there and its inventory and named later mainline receipts were frozen. Unknown unrecorded historical executions cannot be inferred. This is development transfer, not independent method confirmation or novelty; no failed episode is removed and no additional seed, update or episode is admitted by this result. N23 local known-state evidence remains distinct.','']
    (out/'N24_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print({'status':'PASS','reading':reading,'summary':summary,'contrasts':effects});return report

if __name__=='__main__':audit()
