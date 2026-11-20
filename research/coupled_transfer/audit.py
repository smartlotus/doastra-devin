"""Recompute N31 from checksum-verified units; no experiment state is written."""
from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
from research.skill_recovery import common
from research.fte_followup.recovery_validation import paired_effect
from research import lane_provenance
from research.audits.masked_terminal_20261012.n24_result import physical_digest
from . import config

OUT=config.ROOT/'reports/coupled_transfer_20261012'

def require(ok,message):
    if not ok:raise ValueError(message)

def upstream():
    # Reuse the detailed N30 verifier as read-only evidence checks. Refuse any reconstructed drift.
    from unittest.mock import patch
    from research.audits.masked_terminal_20261012 import n30_result
    def compare_json(path,payload):require(common.read_json(path)==payload,'N30 reconstructed report differs: '+str(path))
    def compare_text(path,content,**kwargs):require(path.read_text(encoding=kwargs.get('encoding','utf-8'))==content,'N30 reconstructed prose differs')
    with patch.object(common,'write_json',compare_json),patch.object(Path,'write_text',compare_text):
        proof=n30_result.audit()
    report={'status':'PASS','checked_utc':common.now_utc(),'upstream_contract_digest':proof['contract_digest'],
        'episodes':proof['episodes_verified'],'updates':proof['training_updates'],'upstream_written':False,
        'scope':'same-agent separate raw recomputation, not independent model review'}
    common.write_json(OUT/'UPSTREAM_RECHECK.json',report);return report

def phase_audit(cfg,name):
    c=config.phase_cfg(cfg,name);run=config.RUN/name;pool=common.read_json(run/'pool/RESULT.json')
    accepted=pool['resets'];attempts=sorted(accepted+pool['rejected'],key=lambda r:r['seed']);count=c['pool']['count']
    require(len(accepted)==count and pool['model_forwards']==pool['training_updates']==0,'model-blind complete pool')
    require([r['seed'] for r in attempts]==list(range(c['pool']['low'],attempts[-1]['seed']+1)) and attempts[-1]['seed']<=c['pool']['high'],'first sequential reset probes')
    selected=[]
    for entry in attempts:
        row,a=common.episode_unit(run/'pool','resets',str(entry['seed']))
        require(row==entry and physical_digest(a,'initial_')==row['initial_state_sha256'],'pool physical receipt')
        require(row['valid']==bool(row['initial_dxy']>.015 and row['initial_yaw_error_deg']>5 and not row['block_ee_contact']),'reset admission rule')
        for cam in ('cam_top','cam_side'):
            x=a[cam];require(hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()==row['camera_sha256'][cam],'actual bank pixels')
            require(x.std()>=cfg['camera_health']['min_std_uint8'] and (x==0).mean()<=cfg['camera_health']['max_zero_fraction'],'pool camera health')
        if row['valid']:selected.append(row['seed'])
    require(selected==[r['seed'] for r in accepted],'pool selection ordering')
    rows={};summary={};units={};behavior={}
    for model in cfg['models']:
        pointer=common.read_json(Path(cfg['endpoints'][model]['run'])/'CHECKPOINT.json')['current'];require(pointer['sha256']==cfg['endpoints'][model]['endpoint_sha256'],'fixed source endpoint')
        values=[];metrics=[]
        for entry in accepted:
            key=model+'|'+str(entry['seed']);row,a=common.episode_unit(run/'evaluation','evaluation',key)
            require(row['endpoint_sha256']==pointer['sha256'] and row['initial_state_sha256']==entry['initial_state_sha256']==physical_digest(a,'initial_physical__'),'full reset/endpoint pairing')
            proof=lane_provenance.reconcile(a);require(proof['matches'] and np.array_equal(a['captured_replan_steps'],np.arange(0,len(a['action_xy']),6)),'raw H6 cadence/actions')
            receipts=row['camera_receipts'];require(len(receipts)==len(a['captured_replan_steps']),'camera receipt count')
            require(all({k:v['sha256'] for k,v in f.items()}==entry['camera_sha256'] for f in receipts[0]),'first genuine input pixels paired')
            require(all(v['healthy'] and v['std']>=cfg['camera_health']['min_std_uint8'] and v['zero_fraction']<=cfg['camera_health']['max_zero_fraction'] for fs in receipts for f in fs for v in f.values()),'live camera health')
            require(row['valid'] and row['steps']==len(a['action_xy']) and len(a['dxy'])==row['steps']+1 and row['steps']<=1000,'complete valid time indexing')
            hit=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5));require(bool(len(hit))==row['success'] and (not len(hit) or int(hit[0])==row['steps']),'physical first-success termination')
            require(row['success'] or row['steps']==1000,'failure is not hidden truncation')
            def first(mask):
                indices=np.flatnonzero(mask);return int(indices[0]) if len(indices) else None
            m={'reset_seed':entry['seed'],'success':row['success'],'terminal_stage':row['stage'],'steps':row['steps'],
                'first_contact_action':first(a['ee_block_contact']),'first_near_state':first(a['dxy']<=.015),'first_aligned_state':first(a['yaw_error_deg']<=5),
                'min_dxy_mm':float(a['dxy'].min()*1000),'min_yaw_deg':float(a['yaw_error_deg'].min()),
                'final_dxy_mm':float(a['dxy'][-1]*1000),'final_yaw_deg':float(a['yaw_error_deg'][-1])}
            near=a['dxy']<=.015;aligned=a['yaw_error_deg']<=5
            m['near_and_aligned_separately_but_never_together']=bool(near.any() and aligned.any() and not (near&aligned).any())
            m['alignment_losses']=int((aligned[:-1]&~aligned[1:]).sum())
            units[key]=m|{'action_error':proof['max_abs_error'],'initial_sha256':entry['initial_state_sha256'],'endpoint_sha256':pointer['sha256']}
            values.append(row);metrics.append(m)
        rows[model]=values;summary[model]={'count':count,'successes':sum(r['success'] for r in values),'invalid':0,
            'failure_stages':dict(Counter(r['stage'] for r in values if not r['success']))}
        behavior[model]={'contact':sum(m['first_contact_action'] is not None for m in metrics),'ever_near':sum(m['first_near_state'] is not None for m in metrics),
            'ever_aligned':sum(m['first_aligned_state'] is not None for m in metrics),'separate_not_joint':sum(m['near_and_aligned_separately_but_never_together'] for m in metrics),
            'median_final_dxy_mm':float(np.median([m['final_dxy_mm'] for m in metrics])),
            'median_final_yaw_deg':float(np.median([m['final_yaw_deg'] for m in metrics]))}
    effects={str(s):paired_effect(rows[f'control_{s}'],rows[f'candidate_{s}'],bootstrap_seed=cfg['gate']['bootstrap_seed']) for s in cfg['seeds']}
    reading=config.decide(c,summary,effects);result=common.read_json(run/'evaluation/RESULT.json')
    require(result['summary']==summary and result['contrasts']==effects and result['reading']==reading and result['rows']==rows,'raw aggregate and paired statistics')
    require(result['episodes']==c['episodes'] and result['teacher_action_queries']==result['training_updates']==0,'fixed zero-training/query work')
    ledgers={n:common.read_json(run/n/'budget_ledger.json') for n in ('pool','evaluation')}
    require(ledgers['pool']['reset_probes']>=len(attempts) and ledgers['pool']['reset_probes']<=c['pool']['high']-c['pool']['low']+1,'cumulative reset-probe budget')
    require(ledgers['evaluation']['student_forwards']>=sum(r['generations'] for rs in rows.values() for r in rs) and ledgers['evaluation']['student_forwards']<=c['episodes']*167,'cumulative forward budget')
    discordant={}
    for seed in cfg['seeds']:
        controls={r['reset_seed']:r for r in rows[f'control_{seed}']};candidates={r['reset_seed']:r for r in rows[f'candidate_{seed}']}
        discordant[str(seed)]={'candidate_only':[s for s in selected if candidates[s]['success'] and not controls[s]['success']],
            'control_only':[s for s in selected if controls[s]['success'] and not candidates[s]['success']]}
    return {'status':'PASS','accepted_seeds':selected,'rejected_seeds':[r['seed'] for r in pool['rejected']],
        'summary':summary,'effects':effects,'reading':reading,'behavior':behavior,'discordances':discordant,'units':units,'budgets':ledgers,'episodes_verified':c['episodes']}

def audit():
    cfg=config.load();config.validate(cfg);state=common.read_json(config.RUN/'PIPELINE_STATE.json')
    require(state['status']=='COMPLETE' and not common.owner_alive(config.RUN),'N31 not released/complete')
    require(common.sha256_file(config.RUN/'RESULT.json')==state['result_sha256'],'parent SHA')
    for n,item in state['stages'].items():require(common.sha256_file(Path(item['run'])/'RESULT.json')==item['sha256'],'stage SHA:'+n)
    result=common.read_json(config.RUN/'RESULT.json');phases={n:phase_audit(cfg,n) for n in result['phases']}
    admitted=phases['screen']['reading']['admit_confirmation'];require(admitted==('confirmation' in phases),'confirmation follows frozen gate')
    if not admitted:require(not (config.RUN/'confirmation').exists(),'unadmitted confirmation remained uninspected')
    else:require(not set(phases['screen']['accepted_seeds'])&set(phases['confirmation']['accepted_seeds']),'independent confirmation reset pool')
    proof={'status':'PASS','run':str(config.RUN),'contract_digest':cfg['digest'],'phases':phases,
        'reading':result['reading'],'confirmation_executed':admitted,'training_updates':0,'teacher_sampling':0,
        'scope':cfg['scope'],'review_scope':'same-agent raw recomputation; no independent model reviewer'}
    require(proof['reading']==phases[list(phases)[-1]]['reading'],'final reading')
    common.write_json(OUT/'N31_RAW_AUDIT.json',proof)
    print(json.dumps({'status':'PASS','phases':{n:{k:v[k] for k in ('summary','effects','reading','behavior')} for n,v in phases.items()}},indent=2));return proof
if __name__=='__main__':
    import sys
    upstream() if '--upstream' in sys.argv else audit()
