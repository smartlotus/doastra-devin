from pathlib import Path
import hashlib,json
import numpy as np
from research.skill_recovery import common
from research.rotation_reference.runner import arrays_digest,seed_for
from research.perception_lifecycle.probe import camera_stats
from research.audits.masked_terminal_20261012.n24_result import physical_digest
from research import lane_provenance
from . import config

OUT=common.ROOT/'reports/failure_recovery_20261012'
def require(ok,message):
    if not ok:raise ValueError(message)

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;s=common.read_json(run/'PIPELINE_STATE.json')
    require(s['status']=='COMPLETE' and not common.owner_alive(run),'N32 incomplete/unreleased')
    require(common.sha256_file(run/'RESULT.json')==s['result_sha256'],'parent SHA')
    for stage,item in s['stages'].items():require(common.sha256_file(Path(item['run'])/'RESULT.json')==item['sha256'],'stage SHA:'+stage)
    ledger=common.read_json(run/'evaluation/teacher_query_ledger.json')
    require(ledger['cap_calls']==134 and ledger['attempted_calls']<=134,'frozen teacher budget')
    attempts={}
    for p in (run/'evaluation/attempts').glob('*.json'):
        a=common.read_json(p);require(p.stem==f"attempt_{a['attempt']:04d}",'attempt path');attempts[a['attempt']]=a
    require(sorted(attempts)==list(range(1,ledger['attempted_calls']+1)),'complete attempted inventory')
    rows=[];units=[];samples=[];query_attempts=set();student_calls=0;raw_pins={}
    for cell in cfg['cells']:
        cut=cell['cut_step'];src=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
        b,ba=common.episode_unit(run/'bank','bank',cell['id'])
        require(b['source_initial_sha256']==physical_digest(ba,'initial_physical__')==cell['initial_state_sha256'],'bank true initial physics')
        require(b['physical_sha256']==physical_digest(ba,'physical__') and b['input_sha256']==arrays_digest({k:ba[k] for k in ('cam_top','cam_side','joint_state')}),'complete cut/input bank')
        for cam in ('cam_top','cam_side'):require(all(camera_stats(f,cfg['camera_health'])['healthy'] for f in ba[cam]),'bank pixel health')
        for arm in cfg['arms']:
            key=cell['id']+'|'+arm;r,a=common.episode_unit(run/'evaluation','evaluation',key)
            require(r['valid'] and r['camera_health_all_valid'],'valid healthy episode')
            require(r['student_endpoint_sha256']==cfg['endpoints'][cell['model']]['endpoint_sha256'],'fixed student endpoint')
            require(r['initial_state_sha256']==physical_digest(a,'initial_physical__')==cell['initial_state_sha256'],'paired reset physics')
            require(r['cut_physical_sha256']==physical_digest(a,'cut_physical__')==b['physical_sha256'] and r['first_policy_input_sha256']==b['input_sha256'],'paired complete cut and actual first input')
            require(np.array_equal(a['action_xy'][:cut],src['action_xy'][:cut]),'original prefix actions')
            for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):require(np.allclose(a[field][:cut+1],src[field][:cut+1],atol=1e-8,rtol=0),'all prefix dynamics:'+field)
            proof=lane_provenance.reconcile(a);require(proof['matches'] and np.array_equal(a['captured_replan_steps'],np.arange(0,len(a['action_xy']),6)),'raw H6 execution')
            require(r['steps']==len(a['action_xy']) and len(a['dxy'])==r['steps']+1 and cut<r['steps']<=cut+400,'horizon/indexing')
            hit=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5));require(bool(len(hit))==r['success'] and (not len(hit) or int(hit[0])==r['steps']),'first joint goal termination')
            require(r['success'] or r['steps']==1000,'no hidden failure truncation')
            receipts=r['camera_receipts'];require(len(receipts)==len(a['captured_replan_steps']),'all input receipts')
            require(all(v['healthy'] and v['std']>=cfg['camera_health']['min_std_uint8'] and v['zero_fraction']<=cfg['camera_health']['max_zero_fraction'] for frames in receipts for f in frames for v in f.values()),'live camera health')
            if arm=='student':
                require(not r['queries'],'student no teacher execution');student_calls+=r['generations']-cut//6
            else:
                require([q['step'] for q in r['queries']]==list(range(cut,r['steps'],6)),'complete executed teacher query schedule')
                for q in r['queries']:
                    qr,qa=common.episode_unit(run/'evaluation','teacher_queries',q['key']);step=qr['step']
                    require(qr['cell_id']==cell['id'] and qr['teacher_seed']==seed_for(cfg,cell,step),'fixed query state/seed')
                    require(qr['scheduler']=='DDPMScheduler' and qr['nfe']==100,'DDPM100 actual metadata')
                    require(qa['teacher_raw_chunk'].shape==(16,2) and np.isfinite(qa['teacher_raw_chunk']).all() and np.array_equal(qa['label'],qa['teacher_raw_chunk'][1:7]),'raw serving slice')
                    inputs={k:qa[k] for k in ('cam_top','cam_side','joint_state')}
                    require(qr['input_sha256']==arrays_digest(inputs) and qr['physical_sha256']==physical_digest(qa,'physical__'),'genuine input/physical archive')
                    require(all(camera_stats(x,cfg['camera_health'])['healthy'] for cam in ('cam_top','cam_side') for x in qa[cam]),'query original pixels healthy')
                    if step==cut:require(qr['input_sha256']==b['input_sha256'],'first teacher bank identity')
                    valid=min(6,r['steps']-step);require(q['valid_lanes']==valid and np.array_equal(a['action_xy'][step:step+valid],qa['label'][:valid].astype(a['action_xy'].dtype)),'legal physically executed labels')
                    require(all(qr[k]==v for k,v in attempts[qr['attempt']].items()),'attempt/output linkage')
                    query_attempts.add(qr['attempt']);stem=hashlib.sha256(q['key'].encode()).hexdigest();folder=run/'evaluation/units/teacher_queries'
                    require(common.sha256_file(folder/(stem+'.npz'))==q['sha256'],'query link SHA')
                    samples.append({'cell_id':cell['id'],'key':q['key'],'step':step,'attempt':qr['attempt'],'reset_seed':cell['seed'],'valid_lanes':valid,
                        'query_file':str(folder/(stem+'.npz')),'query_sha256':q['sha256'],'receipt_file':str(folder/(stem+'.json')),
                        'receipt_sha256':common.sha256_file(folder/(stem+'.json')),'input_sha256':qr['input_sha256'],'physical_sha256':qr['physical_sha256']})
            def first(x):
                ix=np.flatnonzero(x);return int(ix[0]+cut) if len(ix) else None
            coarse='complete' if r['success'] else ('approach' if not (a['dxy']<.030).any() else ('rotation_completion' if not (a['yaw_error_deg']<=5).any() else 'endgame'))
            if coarse=='approach':coarse='approach_contact_no_progress' if a['ee_block_contact'].any() else 'approach_no_contact'
            require(r['stage']==coarse,'raw failure stage')
            stem=hashlib.sha256(key.encode()).hexdigest();npz=run/'evaluation/units/evaluation'/(stem+'.npz');raw_pins[str(npz)]=common.sha256_file(npz)
            units.append({'cell_id':cell['id'],'model':cell['model'],'reset_seed':cell['seed'],'arm':arm,'success':r['success'],'steps':r['steps'],
                'continuation_actions':r['steps']-cut,'final_dxy_mm':float(a['dxy'][-1]*1000),'final_yaw_deg':float(a['yaw_error_deg'][-1]),
                'min_post_cut_dxy_mm':float(a['dxy'][cut:].min()*1000),'min_post_cut_yaw_deg':float(a['yaw_error_deg'][cut:].min()),
                'first_post_cut_near_state':first(a['dxy'][cut:]<=.015),'first_post_cut_aligned_state':first(a['yaw_error_deg'][cut:]<=5),
                'post_cut_contact_actions':int(a['ee_block_contact'][cut:].sum()),'stage':coarse,'raw_action_error':proof['max_abs_error'],
                'bank_input_sha256':b['input_sha256'],'bank_physical_sha256':b['physical_sha256'],'historical_pixels_match':b['historical_pixels_match']})
            rows.append(r)
    require(len(samples)==len(query_attempts)==ledger['attempted_calls'],'no missing/duplicate/orphan teacher attempts')
    require((run/'bank/RESULT.json').stat().st_mtime<min(p.stat().st_mtime for p in (run/'evaluation/attempts').glob('*.json')),'all banks committed before new teacher outcomes')
    result=common.read_json(run/'RESULT.json');reading=config.decide(cfg,rows)
    require(result['reading']==reading and {(r['cell_id'],r['arm']):r for r in rows}=={(r['cell_id'],r['arm']):r for r in result['rows']},'complete result/decision recomputation')
    budget=common.read_json(run/'evaluation/budget_ledger.json');require(student_calls<=budget['student_forwards']<=134,'actual cumulative student budget')
    report={'status':'PASS','run':str(run),'contract_digest':cfg['digest'],'episodes_verified':4,'units':units,'reading':reading,
        'teacher_attempts':ledger['attempted_calls'],'executed_label_contexts':len(samples),'executed_label_lanes':sum(q['valid_lanes'] for q in samples),
        'samples':samples,'student_forward_ledger':budget['student_forwards'],'raw_npz_sha256':raw_pins,
        'budgets':{k:common.read_json(run/k/'budget_ledger.json') for k in ('bank','evaluation')},
        'training_updates':0,'new_reset_states':0,'scope':cfg['scope'],'review':'same-agent raw recomputation, not independent model review'}
    common.write_json(OUT/'N32_RAW_AUDIT.json',report);print(json.dumps({k:report[k] for k in ('status','reading','units','teacher_attempts','executed_label_lanes','student_forward_ledger')},indent=2));return report
if __name__=='__main__':audit()
