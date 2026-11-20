"""Requalify N29 executed labels without rewriting the original run/audit."""
from pathlib import Path
import hashlib
import numpy as np
from research.skill_recovery import common
from research.coupled_goal import config
from research.rotation_reference.runner import arrays_digest,seed_for
from research.perception_lifecycle.probe import camera_stats
from research import lane_provenance
from .n26_result import require,physical

OUT=common.ROOT/'reports/coupled_goal_20261012'


def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;cell=cfg['cell']
    state=common.read_json(run/'PIPELINE_STATE.json')
    require(state['status']=='COMPLETE' and not common.owner_alive(run),'N29 not released')
    require(common.sha256_file(run/'RESULT.json')==state['result_sha256'],'parent result SHA')
    for stage in ('bank','evaluation'):
        require(common.sha256_file(run/stage/'RESULT.json')==state['stages'][stage]['sha256'],'stage result SHA')
    source_row,source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])
    require(not source_row['success'] and physical(source,'initial_physical__')==cell['initial_state_sha256'],'archived source reset/failed anchor')
    row,a=common.episode_unit(run/'evaluation','evaluation',cell['id']+'|teacher')
    bank,bdata=common.episode_unit(run/'bank','bank',cell['bank_key'])
    require(bank['source_initial_sha256']==cell['initial_state_sha256'],'bank enforced reset identity')
    require(physical(bdata,'physical__')==bank['physical_sha256']==physical(a,'cut_physical__'),'complete cut physics')
    require(arrays_digest({k:bdata[k] for k in ('cam_top','cam_side','joint_state')})==bank['input_sha256'],'actual bank input checksum')
    require(row['valid'] and row['camera_health_all_valid'] and row['success'],'qualified successful teacher episode')
    require(row['steps']==len(a['action_xy']) and len(a['dxy'])==row['steps']+1 and row['cut_step']==870 and row['steps']<=1000,'episode indexing/horizon')
    require(np.array_equal(a['action_xy'][:870],source['action_xy'][:870]),'exact source prefix actions')
    require(hashlib.sha256(np.ascontiguousarray(source['action_xy'][:870]).tobytes()).hexdigest()==cell['source_prefix_action_sha256'],'frozen prefix SHA')
    for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
        require(np.allclose(a[field][:871],source[field][:871],atol=1e-8,rtol=0),'prefix dynamics:'+field)
    proof=lane_provenance.reconcile(a)
    require(proof['matches'] and np.array_equal(a['captured_replan_steps'],np.arange(0,row['steps'],6)),'H6 applied action proof')
    success=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5))
    require(len(success)>0 and int(success[0])==row['steps'],'first physical success/termination')
    require(len(row['camera_receipts'])==len(a['captured_replan_steps']),'served camera receipt count')
    require(all(v['healthy'] and v['std']>=cfg['camera_health']['min_std_uint8'] and v['zero_fraction']<=cfg['camera_health']['max_zero_fraction'] for frames in row['camera_receipts'] for f in frames for v in f.values()),'served camera health')
    ledger=common.read_json(run/'evaluation/teacher_query_ledger.json')
    require(ledger['cap_calls']==42 and ledger['attempted_calls']<=42,'original query cap')
    attempts={}
    for p in (run/'evaluation/attempts').glob('*.json'):
        q=common.read_json(p);require(p.stem==f"attempt_{q['attempt']:04d}",'attempt path identity');attempts[q['attempt']]=q
    require(sorted(attempts)==list(range(1,ledger['attempted_calls']+1)),'complete attempted-call inventory')
    samples=[]
    require([q['step'] for q in row['queries']]==list(range(870,row['steps'],6)),'executed query cadence')
    for q in row['queries']:
        qr,qa=common.episode_unit(run/'evaluation','teacher_queries',q['key'])
        require(q['key']==f"{cell['id']}|teacher|{qr['step']}" and qr['cell_id']==cell['id'],'query key/cell')
        require(qr['teacher_seed']==seed_for(cfg,cell,qr['step']) and qr['scheduler']=='DDPMScheduler' and qr['nfe']==100,'fixed teacher sampling')
        require(qa['teacher_raw_chunk'].shape==(16,2) and np.isfinite(qa['teacher_raw_chunk']).all() and np.array_equal(qa['label'],qa['teacher_raw_chunk'][1:7]),'raw16 exact slice')
        require(physical(qa,'physical__')==qr['physical_sha256'],'query full physics')
        require(arrays_digest({k:qa[k] for k in ('cam_top','cam_side','joint_state')})==qr['input_sha256'],'query genuine image/joint checksum')
        for camera in ('cam_top','cam_side'):
            require(all(camera_stats(frame,cfg['camera_health'])['healthy'] for frame in qa[camera]),'archived input health')
        require(all(attempts[qr['attempt']][k]==qr[k] for k in attempts[qr['attempt']]),'attempt/output receipt link')
        if qr['step']==870:
            require(qr['input_sha256']==bank['input_sha256'] and qr['input_source']=='registered_cut_bank','first input bank pairing')
        else:require(qr['input_source']=='genuine_live_window','subsequent actual live input')
        lanes=min(6,row['steps']-qr['step'])
        require(lanes>0 and np.array_equal(a['action_xy'][qr['step']:qr['step']+lanes],qa['label'][:lanes].astype(a['action_xy'].dtype)),'actual executed teacher lanes')
        stem=hashlib.sha256(q['key'].encode()).hexdigest();folder=run/'evaluation/units/teacher_queries'
        require(common.sha256_file(folder/(stem+'.npz'))==q['sha256'],'query link SHA')
        samples.append({'key':q['key'],'step':qr['step'],'query_file':str(folder/(stem+'.npz')),'query_sha256':q['sha256'],
            'receipt_file':str(folder/(stem+'.json')),'receipt_sha256':common.sha256_file(folder/(stem+'.json')),
            'valid_lanes':lanes,'reset_seed':cell['seed'],'input_sha256':qr['input_sha256'],'input_source':qr['input_source']})
    require(len(samples)==ledger['attempted_calls']==12 and sum(s['valid_lanes'] for s in samples)==68 and samples[-1]['valid_lanes']==2,'complete68-lane source')
    require((run/'bank/RESULT.json').stat().st_mtime<min(p.stat().st_mtime for p in (run/'evaluation/attempts').glob('*.json')),'bank before outcomes')
    report={'status':'PASS_EXECUTED_SUPERVISION','run':str(run),'contract_digest':cfg['digest'],'episodes':1,'contexts':12,'executed_lanes':68,
        'terminal_valid_lanes':2,'teacher_attempted_calls':12,'source_step':870,'success_step':938,'reading':config.decide(cfg,row),
        'samples':samples,'source_initial_sha256':cell['initial_state_sha256'],'bank_physical_sha256':bank['physical_sha256'],
        'bank_input_sha256':bank['input_sha256'],'bank_stage_sha256':state['stages']['bank']['sha256'],
        'limitations':['Evaluation arrays named initial_physical__ were captured at rollout finish by the frozen runner; they are not reset snapshots and were not used as reset evidence.',
            'Reset identity relies on frozen ResetGuard, true archived N28 initial arrays and independently checked prefix/cut correspondence.',
            'Original teacher_action_queries=157 includes scripted-prefix H6 server calls; actual denoising ledger is12.',
            'Engineering preflights sampled this selected state before formal execution; this is exploratory reused-state feasibility, not blind or independent confirmation.'],
        'raw_evidence_rewritten':False,'new_sampling':0,'new_training':0}
    common.write_json(OUT/'N29_SUPERVISION_AUDIT_V2.json',report)
    print({'status':report['status'],'contexts':12,'executed_lanes':68,'terminal_valid_lanes':2})
    return report


if __name__=='__main__':audit()
