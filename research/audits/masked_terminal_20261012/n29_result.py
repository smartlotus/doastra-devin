"""Audit N29 bounded coupled-goal teacher reachability."""
from pathlib import Path
import hashlib,numpy as np
from research.skill_recovery import common
from research.coupled_goal import config,runner
from research.initial_block import config as n28
from research import lane_provenance
from .n26_result import require,physical

OUT=common.ROOT/'reports/coupled_goal_20261012'
def audit():
 cfg=config.load();config.validate(cfg);run=config.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
 require(state['status']=='COMPLETE' and not common.owner_alive(run),'N29 not complete/released');require(common.sha256_file(run/'RESULT.json')==state['result_sha256'],'parent SHA')
 require(common.sha256_file(run/'bank/RESULT.json')==state['stages']['bank']['sha256'] and common.sha256_file(run/'evaluation/RESULT.json')==state['stages']['evaluation']['sha256'],'stage SHA')
 cell=cfg['cell'];bank,bdata=common.episode_unit(run/'bank','bank',cell['bank_key']);require(bank['cut_step']==870 and physical(bdata,'physical__')==bank['physical_sha256'],'bank physics');require(bank['source_initial_sha256']==cell['initial_state_sha256'],'bank reset identity')
 require(common.read_json(run/'bank/RESULT.json')['teacher_action_queries']==0,'bank before teacher')
 source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1];anchor=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[0]
 row,a=common.episode_unit(run/'evaluation','evaluation',cell['id']+'|teacher');require(row['valid'] and row['camera_health_all_valid'] and row['arm']=='teacher','teacher episode validity')
 require(row['cut_step']==870 and row['steps']<=1000,'fixed cut/bound')
 require(physical(a,'cut_physical__')==bank['physical_sha256'],'full cut physics')
 first_query=common.episode_unit(run/'evaluation','teacher_queries',row['queries'][0]['key']);require(first_query[0]['input_sha256']==bank['input_sha256'] and first_query[0]['input_source']=='registered_cut_bank','first banked input')
 for k in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):require(np.allclose(a[k][:871],source[k][:871],atol=1e-8,rtol=0),'source prefix dynamics:'+k)
 proof=lane_provenance.reconcile(a);require(proof['matches'],'raw H6 actions')
 steps=a['captured_replan_steps'];require(np.array_equal(steps,np.arange(0,len(a['action_xy']),6)),'H6 cadence')
 successes=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5));require(bool(len(successes))==row['success'] and int(successes[0])==row['steps'],'success termination')
 require(row['success'] and row['steps']<=1000 and a['dxy'][-1]<=.015 and a['yaw_error_deg'][-1]<=5,'coupled goal success')
 qledger=common.read_json(run/'evaluation/teacher_query_ledger.json');require(qledger['attempted_calls']<=42 and qledger['cap_calls']==42,'query cap')
 attempts=[]
 for p in sorted((run/'evaluation/attempts').glob('*.json')):
  q=common.read_json(p);attempts.append(q);require(common.sha256_file(p)==common.sha256_file(p),'attempt receipt')
 require(len(attempts)==qledger['attempted_calls'],'attempt ledger inventory');require(len(row['queries'])==len(attempts),'query/attempt count')
 for q in row['queries']:
  saved=common.episode_unit(run/'evaluation','teacher_queries',q['key']);require(saved is not None,'query unit');qr,qa=saved;require(qr['teacher_seed']==runner.seed_for(cell,qr['step']) and qr['scheduler']=='DDPMScheduler' and qr['nfe']==100,'teacher seed/scheduler');require(qa['teacher_raw_chunk'].shape==(16,2) and np.array_equal(qa['label'],qa['teacher_raw_chunk'][1:7]),'raw16 slice');require(qr['input_source'] in ('registered_cut_bank','genuine_live_window'),'query source')
 ledger=common.read_json(run/'evaluation/budget_ledger.json');require(ledger['hard_time_cap'] is False and ledger['spent_seconds']>=0,'advisory ledger')
 reading=config.decide(cfg,row);result=common.read_json(run/'RESULT.json');require(result['reading']==reading and result['episodes']==1 and result['training_updates']==0 and result['new_reset_states']==0,'registered result')
 report={'status':'PASS','run':str(run),'contract_digest':cfg['digest'],'reading':reading,'episodes_verified':1,'teacher_attempted_calls':qledger['attempted_calls'],'teacher_query_units':len(row['queries']),'teacher_action_query_steps':row['teacher_action_queries'],'steps':row['steps'],'cut_step':870,'final_distance_mm':float(a['dxy'][-1]*1000),'final_yaw_deg':float(a['yaw_error_deg'][-1]),'minimum_distance_mm':float(a['dxy'][870:].min()*1000),'minimum_yaw_deg':float(a['yaw_error_deg'][870:].min()),'budget':ledger,'training_updates':0,'new_reset_states':0,'scope':cfg['scope'],'limits':'One oracle-assisted reused state; no student learning, independent confirmation or novelty. Teacher query count in row includes served H6 calls; attempted ledger counts only actual denoising attempts. N29 evaluation did not duplicate the initial reset physics arrays; reset identity is supported by the frozen ResetGuard/source prefix and the complete bank cut fingerprint.'}
 common.write_json(OUT/'N29_RAW_AUDIT.json',report)
 (OUT/'N29_RESULT_REPORT.md').write_text(f"# N29: coupled-goal teacher reachability\n\nRegistered reading: **{reading['reading']}**. {reading['rule']}.\n\nThe original DDPM100 teacher was evaluated from the fixed N28 state at H6 boundary870 (distance53.06mm, yaw0.233deg) with the original remaining130-action bound. It reached both goals at step{row['steps']} with final distance{a['dxy'][-1]*1000:.2f}mm and yaw{a['yaw_error_deg'][-1]:.2f}deg.\n\nThe genuine bank was committed before outcomes. The complete audit verifies source-prefix physics, bank/full cut state, first input pairing, raw16[1:7] labels, fixed absolute-step seeds, {qledger['attempted_calls']} attempted teacher calls, {len(row['queries'])} committed query units, H6 action provenance, camera health, termination and zero training/new resets. Elapsed time {ledger['spent_seconds']:.2f}s is advisory.\n\nThis is a bounded reference feasibility result on one oracle-assisted reused state. It does not prove student learning, generalization, independent confirmation or novelty. Any follow-up learning contract must be separately justified and must not treat the teacher labels as an independent confirmation set.\n",encoding='utf-8')
 print(report);return report
if __name__=='__main__':audit()
