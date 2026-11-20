"""Complete N30 masks, matched updates/four cursors and coupled-state audit."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.coupled_learning import config,training
from research.angular_supervision.training import feature_pool
from research.angular_supervision.features import validate_masks
from research.baseline_stability.training import load_checkpoint
from research.late_supervision.training import state_digest,late_indices
from research import lane_provenance
from .n26_result import require,physical

OUT=common.ROOT/'reports/coupled_learning_20261012'

def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
    require(state['status']=='COMPLETE' and not common.owner_alive(run),'N30 not complete/released')
    require(common.sha256_file(run/'RESULT.json')==state['result_sha256'],'parent SHA')
    for item in state['stages'].values():require(common.sha256_file(Path(item['run'])/'RESULT.json')==item['sha256'],'stage SHA')
    manifest=common.read_json(cfg['angular_manifest']);coupled=feature_pool(run/'features');old=feature_pool(cfg['old_features']);angular=feature_pool(cfg['angular_features'])
    require(coupled['z'].shape==(12,cfg['feature_dim']) and np.isfinite(coupled['z']).all(),'coupled feature shape')
    validate_masks(coupled['labels'],coupled['masks'],[q['valid_lanes'] for q in manifest['samples']])
    require(coupled['masks'].sum()==136 and np.all(coupled['masks'][-1,:2]==1) and np.all(coupled['masks'][-1,2:]==0),'68 genuine executed lanes')
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    for i,q in enumerate(manifest['samples']):
        row,a=common.episode_unit(run/'features','features',q['key'])
        require(row['query_sha256']==q['query_sha256'] and row['valid_lanes']==q['valid_lanes'],'feature provenance')
        require(np.array_equal(a['z'],coupled['z'][i]) and np.array_equal(a['label'],coupled['labels'][i]) and np.array_equal(a['mask'],coupled['masks'][i]),'feature aggregate')
        require(common.sha256_file(q['query_file'])==q['query_sha256'],'original query SHA')
        with np.load(q['query_file'],allow_pickle=False) as raw:
            require(np.array_equal(raw['label'],raw['teacher_raw_chunk'][1:7]) and np.array_equal(stats.normalize(raw['label']).astype(np.float32),coupled['labels'][i]),'raw label/normalization')
    dense_manifest=common.read_json(Path(cfg['dense_cache'])/'MANIFEST.json');groups=sum(v['groups'] for v in dense_manifest['groups'].values() if v['split']=='train')
    training_reports={};endpoints={}
    for seed in cfg['seeds']:
        source,sp=load_checkpoint(cfg['initial'][str(seed)]['run'])
        require(sp['sha256']==cfg['initial'][str(seed)]['sha256'] and training.optimizer_steps(source['optimizer'])==3400,'matched original endpoint')
        rng=training.FourSamplers(seed,100000,200000,300000)
        for k in ('original','late','angular'):getattr(rng,k).bit_generator.state=source['sampler_rng'][k]
        coupled_init=state_digest(rng.coupled.bit_generator.state)
        for _ in range(200):
            rng.original.integers(groups,size=64);late_indices(old['reset_seeds'],rng.late,192);late_indices(angular['reset_seeds'],rng.angular,96);rng.coupled.integers(12,size=48)
        expected=state_digest(rng.state)
        for arm in ('control','candidate'):
            model=f'{arm}_{seed}';path=run/'training'/model;saved,p=load_checkpoint(path);r=common.read_json(path/'RESULT.json');init=common.read_json(path/'INITIALIZATION.json')
            require(saved['step']==r['updates']==200 and training.optimizer_steps(saved['optimizer'])==3600,'200 actual updates/3600 endpoint')
            require(r['identity']==saved['identity']==f"{cfg['digest']}|{arm}|{seed}" and r['endpoint_sha256']==p['sha256'],'endpoint identity')
            require(init['head_sha256']==state_digest(source['head']) and init['optimizer_sha256']==state_digest(source['optimizer']),'same model/AdamW initialization')
            require(init['source_sampler_sha256']==init['restored_source_sampler_sha256']==state_digest(source['sampler_rng']) and init['coupled_initial_sampler_sha256']==coupled_init,'three source cursors/fourth seed')
            require(state_digest(saved['sampler_rng'])==r['sampler_sha256']==expected,'independent200-update four-stream reconstruction')
            mixture={'dense':192,'old_late':96,'old_angular':96 if arm=='control' else 48,'coupled':0 if arm=='control' else 48}
            require(r['mixture']==mixture,'registered mixture')
            endpoints[model]=p['sha256'];training_reports[model]={'source_sha256':sp['sha256'],'endpoint_sha256':p['sha256'],'new_updates':200,'AdamW_before':3400,'AdamW_after':3600,'sampler_sha256':expected,'mixture':mixture}
    rows=[];units=[]
    for cell in cfg['states']:
        source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
        bank,_=common.episode_unit(cell['bank_run'],'bank',cell['bank_key']);cut=cell['cut_step']
        for model in cfg['models']:
            row,a=common.episode_unit(run/'evaluation','evaluation',model+'|'+cell['id'])
            require(row['valid'] and row['camera_health_all_valid'] and row['teacher_action_queries']==0,'episode valid/no teacher sampling')
            require(row['model']==model and row['state_id']==cell['id'] and row['endpoint_sha256']==endpoints[model],'evaluated endpoint')
            require(row['initial_state_sha256']==cell['initial_state_sha256']==physical(a,'initial_physical__'),'true initial physics')
            require(row['cut_physical_sha256']==bank['physical_sha256']==physical(a,'cut_physical__') and row['first_policy_input_sha256']==bank['input_sha256'],'full cut/banked first input pairing')
            require(np.array_equal(a['action_xy'][:cut],source['action_xy'][:cut]),'exact source prefix')
            for field in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                require(np.allclose(a[field][:cut+1],source[field][:cut+1],atol=1e-8,rtol=0),'prefix dynamics:'+field)
            action=lane_provenance.reconcile(a)
            require(action['matches'] and np.array_equal(a['captured_replan_steps'],np.arange(0,len(a['action_xy']),6)),'raw H6 actions')
            require(row['steps']==len(a['action_xy']) and len(a['dxy'])==row['steps']+1 and row['steps']<=cut+cell['continuation_steps'],'per-state original horizon')
            successes=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5))
            require(bool(len(successes))==row['success'] and (not len(successes) or int(successes[0])==row['steps']),'physical success/termination')
            require(len(row['camera_receipts'])==len(a['captured_replan_steps']) and all(v['healthy'] and v['std']>=cfg['camera_health']['min_std_uint8'] and v['zero_fraction']<=cfg['camera_health']['max_zero_fraction'] for frames in row['camera_receipts'] for f in frames for v in f.values()),'camera health/provenance')
            rows.append(row);units.append({'model':model,'state_id':cell['id'],'success':row['success'],'steps':row['steps'],'distance_mm':float(a['dxy'][-1]*1000),'yaw_deg':float(a['yaw_error_deg'][-1]),'raw_action_error':action['max_abs_error']})
    reading=config.decide(cfg,rows);result=common.read_json(run/'RESULT.json')
    require(reading==result['reading'] and result['episodes']==8 and result['teacher_action_queries']==0 and result['new_reset_states']==0,'complete aggregate/reading')
    require({(r['model'],r['state_id']):r for r in rows}=={(r['model'],r['state_id']):r for r in result['rows']},'raw aggregate consistency')
    budgets={name:common.read_json(Path(item['run'])/'budget_ledger.json') for name,item in state['stages'].items()}
    require(all(b['hard_time_cap'] is False for b in budgets.values()),'advisory time policy')
    report={'status':'PASS','run':str(run),'contract_digest':cfg['digest'],'feature_contexts':12,'executed_supervision_lanes':68,'training_updates':800,
        'trainings':training_reports,'episodes_verified':8,'units':units,'reading':reading,'budgets':budgets,'new_teacher_action_queries':0,'new_reset_states':0,
        'scope':cfg['scope'],'source_qualification':cfg['angular_manifest']}
    common.write_json(OUT/'N30_RAW_AUDIT.json',report)
    lines=['# N30: matched local coupled-recovery learning','',f"Registered reading: **{reading['reading']}**. {reading['rule']}.",'',
        'Twelve requalified genuine N29 contexts supervise68 executed lanes, with only2 terminal lanes. Four equal200-update trainings clone the corresponding N27 candidate at actual AdamW3400, restore all three old streams, and add a fourth matched coupled stream. Control retains192 dense/96 old late/96 angular contexts; candidate uses192/96/48/48. Actual counters reach3600 and all four sampling histories were independently reconstructed.','',
        '| State | Endpoint | Success | Terminal step | Distance mm | Yaw deg |','|---|---|---|---:|---:|---:|']
    lines += [f"| {u['state_id']} | {u['model']} | {u['success']} | {u['steps']} | {u['distance_mm']:.2f} | {u['yaw_deg']:.2f} |" for u in units]
    lines += ['',f"Work:800 new updates,8/8 valid H6 continuations,zero new teacher sampling/reset selection. Stage elapsed:{sum(b['spent_seconds'] for b in budgets.values()):.2f}s, advisory; not GPU-only cost.",'',
        'The two cut states share one reused reset and different saved histories, including an earlier oracle-assisted history at the coupled cut. These are supervised/development states, not independent samples, transfer, confirmation or novelty. Coupled continuation remains130 actions and angular continuation400; no horizon is expanded. Full initial/cut fingerprints, banked first inputs, source prefix actions/dynamics, raw H6 actions, healthy camera receipts and simultaneous goal termination passed audit.','',
        'The result closes or advances only this fixed mixture/update recipe. No seed, update, horizon or coefficient sweep is admitted by a null result; a positive would require a separately designed transfer experiment.','']
    (OUT/'N30_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print({'status':'PASS','reading':reading,'updates':800,'episodes':8});return report
if __name__=='__main__':audit()
