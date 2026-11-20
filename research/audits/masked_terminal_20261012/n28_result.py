"""Audit a single archived teacher block and every subsequent student command."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.initial_block import config,runner
from research.baseline_stability.training import load_checkpoint
from research import lane_provenance
from .n26_result import require,physical

OUT=common.ROOT/'reports/initial_block_20261012'


def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
    require(state['status']=='COMPLETE' and not common.owner_alive(run),'N28 not complete/released')
    require(common.sha256_file(run/'RESULT.json')==state['result_sha256'],'parent result SHA')
    require(common.sha256_file(run/'evaluation/RESULT.json')==state['stages']['evaluation']['sha256'],'stage SHA')
    rows=[];units=[]
    for cell in cfg['states']:
        source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
        bank,data=common.episode_unit(cell['bank_run'],'bank',cell['bank_key']);block=runner.teacher_block(cfg,cell);cut=cell['cut_step']
        teacher,teacher_trace=common.episode_unit(common.ROOT/'runs/banked_rotation_20261012/evaluation','evaluation',cell['bank_key']+'|teacher')
        require(teacher['success'] and np.array_equal(teacher_trace['action_xy'][cut:cut+6],block),'teacher source block actual execution')
        for model in cfg['models']:
            path=cfg['endpoints'][model]['run'];payload,endpoint=load_checkpoint(path)
            require(endpoint['sha256']==cfg['endpoints'][model]['endpoint_sha256'] and {int(v['step'].item()) for v in payload['optimizer']['state'].values()}=={3400},'unchanged source endpoint/optimizer')
            key=model+'|'+cell['id'];row,a=common.episode_unit(run/'evaluation','evaluation',key)
            baseline,anchor=common.episode_unit(cfg['anchor_run'],'evaluation',key)
            require(baseline==cfg['anchors'][key] and not baseline['success'],'frozen failed anchor')
            require(row['valid'] and row['camera_health_all_valid'] and row['teacher_action_queries']==0 and row['substituted_blocks']==1,'valid single-block diagnostic')
            require(row['endpoint_sha256']==endpoint['sha256'] and row['model']==model and row['state_id']==cell['id'],'endpoint and key identity')
            require(row['initial_state_sha256']==cell['initial_state_sha256']==physical(a,'initial_physical__'),'complete initial physics')
            require(row['cut_physical_sha256']==bank['physical_sha256']==physical(a,'cut_physical__') and row['first_policy_input_sha256']==bank['input_sha256'],'complete cut and bank input')
            require(row['first_policy_input_sha256']==baseline['first_policy_input_sha256'] and row['cut_physical_sha256']==baseline['cut_physical_sha256'],'historical anchor pairing')
            require(np.array_equal(a['action_xy'][:cut],source['action_xy'][:cut]),'prefix actions unchanged')
            for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                require(np.allclose(a[field][:cut+1],source[field][:cut+1],atol=cfg['prefix_tolerance'],rtol=0),'prefix dynamics:'+field)
                require(np.allclose(a[field][cut:cut+7],teacher_trace[field][cut:cut+7],atol=cfg['prefix_tolerance'],rtol=0),'teacher first-block dynamics:'+field)
            steps=a['captured_replan_steps'];raw=a['raw_predicted_chunks'];applied=a['captured_predicted_chunks']
            require(np.array_equal(steps,np.arange(0,len(a['action_xy']),6)) and raw.shape==applied.shape,'H6 cadence/count')
            idx=list(steps).index(cut)
            require(np.array_equal(applied[idx],block) and np.array_equal(a['action_xy'][cut:cut+6],block),'six exact applied teacher actions')
            require(np.array_equal(np.delete(raw,idx,axis=0),np.delete(applied,idx,axis=0)),'all other predictions untouched')
            old_idx=list(anchor['captured_replan_steps']).index(cut)
            error=float(np.abs(raw[idx]-anchor['captured_predicted_chunks'][old_idx]).max())
            require(error<1e-6,'raw initial student differs materially from anchor')
            proof=lane_provenance.reconcile(a);require(proof['matches'],'applied action reconstruction')
            require(row['steps']==len(a['action_xy']) and row['steps']<=cut+400,'bounded continuation')
            successes=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5))
            require(bool(len(successes))==row['success'] and (not len(successes) or int(successes[0])==row['steps']),'physical success/termination')
            require(len(row['camera_receipts'])==len(steps) and all(v['healthy'] and v['std']>=cfg['camera_health']['min_std_uint8'] and v['zero_fraction']<=cfg['camera_health']['max_zero_fraction'] for frames in row['camera_receipts'] for frame in frames for v in frame.values()),'served camera health')
            rows.append(row);units.append({'model':model,'state_id':cell['id'],'anchor_success':False,'success':row['success'],'steps':row['steps'],
                'final_distance_mm':float(a['dxy'][-1]*1000),'final_yaw_deg':float(a['yaw_error_deg'][-1]),
                'minimum_distance_mm':float(a['dxy'][cut:].min()*1000),'minimum_yaw_deg':float(a['yaw_error_deg'][cut:].min()),
                'initial_raw_anchor_max_error_m':error,'post_teacher_block_distance_mm':float(a['dxy'][cut+6]*1000),'post_teacher_block_yaw_deg':float(a['yaw_error_deg'][cut+6])})
    reading=config.decide(cfg,rows);result=common.read_json(run/'RESULT.json');ledger=common.read_json(run/'evaluation/budget_ledger.json')
    require(result['reading']==reading and result['episodes']==4 and result['training_updates']==result['teacher_action_queries']==result['new_reset_states']==0,'complete registered counts/decision')
    require({(r['model'],r['state_id']):r for r in result['rows']}=={(r['model'],r['state_id']):r for r in rows},'aggregate rows')
    require(ledger['hard_time_cap'] is False and not (run/'evaluation/teacher_query_ledger.json').exists(),'advisory timing/zero sampling provenance')
    report={'status':'PASS','run':str(run),'contract_digest':cfg['digest'],'episodes_verified':4,'reading':reading,'units':units,'budget':ledger,
        'training_updates':0,'teacher_action_queries':0,'new_reset_states':0,'source_teacher_sunk_attempted_calls':239,
        'scope':cfg['scope'],'limits':'Two reused states and two heads, oracle first block rather than acquired student skill. Later camera inputs have receipts rather than a full new RGB dataset.'}
    common.write_json(OUT/'N28_RAW_AUDIT.json',report)
    lines=['# N28: one exact initial recovery block','',f"Registered reading: **{reading['reading']}**. {reading['rule']}.",'',
        '| State | Fixed endpoint | Anchor success | One-block success | Terminal step | Final distance mm | Final yaw deg |','|---|---|---|---|---:|---:|---:|']
    lines += [f"| {u['state_id']} | {u['model']} | False | {u['success']} | {u['steps']} | {u['final_distance_mm']:.2f} | {u['final_yaw_deg']:.2f} |" for u in units]
    lines += ['',f"Four valid continuations,zero new teacher sampling/optimization/reset selection. Accumulated stage elapsed:{ledger['spent_seconds']:.2f}s, advisory. The source teacher experiment used239 attempts; reuse of its block is an oracle diagnostic and not free online teacher deployment.",'',
        'The independent audit verifies unchanged actual N27 endpoints/3400 optimizer counters, complete initial/cut state and same first-bank input versus the archived failed anchors, exact source prefix and teacher first-six dynamics, initial raw student predictions, exactly one applied substitution, all other raw/applied equality, H6 execution, healthy cameras, physical termination and the complete fixed reading. The native STOP/re-entry uses episode replay, not an arbitrary-instruction simulator snapshot.','',
        'The outcome addresses sufficiency of one initial block on two reused angular cases, not the general cause of failure, student learning, independent confirmation or novelty. No additional block count, horizon, seed or state sweep is admitted by this result.','']
    (OUT/'N28_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print({'status':'PASS','reading':reading,'units':units});return report


if __name__=='__main__':audit()
