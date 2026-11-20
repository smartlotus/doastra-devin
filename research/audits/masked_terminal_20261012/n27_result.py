"""Independent complete N27 input/update/trajectory and registered-reading audit."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.angular_supervision import config,training,features
from research.baseline_stability.training import load_checkpoint
from research.late_supervision.training import state_digest,late_indices
from research.rotation_reference.runner import arrays_digest
from research import lane_provenance
from .n26_result import require,physical

OUT=common.ROOT/'reports/angular_supervision_20261012'


def audit():
    cfg=config.load();config.validate(cfg);run=config.RUN
    state=common.read_json(run/'PIPELINE_STATE.json')
    require(state['status']=='COMPLETE' and not common.owner_alive(run),'N27 not complete/released')
    require(common.sha256_file(run/'RESULT.json')==state['result_sha256'],'parent result SHA')
    for item in state['stages'].values():
        require(common.sha256_file(Path(item['run'])/'RESULT.json')==item['sha256'],'stage result SHA')
    support=common.read_json(cfg['angular_manifest'])
    receipt=common.read_json(run/'features/RESULT.json')
    require(receipt['samples']==104 and receipt['executed_lanes']==616 and receipt['teacher_action_queries']==0,'complete qualified angular feature count')
    angular=training.feature_pool(run/'features');old=training.feature_pool(cfg['old_features'])
    features.validate_masks(angular['labels'],angular['masks'],[s['valid_lanes'] for s in support['samples']])
    require(angular['z'].shape==(104,cfg['feature_dim']) and np.isfinite(angular['z']).all(),'conditioning tensor shape/finite')
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']))
    for i,sample in enumerate(support['samples']):
        row,a=common.episode_unit(run/'features','features',sample['key'])
        require(row['query_sha256']==sample['query_sha256'] and row['valid_lanes']==sample['valid_lanes'],'feature source link')
        require(np.array_equal(a['z'],angular['z'][i]) and np.array_equal(a['label'],angular['labels'][i]) and np.array_equal(a['mask'],angular['masks'][i]),'feature aggregate/committed unit')
        require(angular['reset_seeds'][i]==sample['reset_seed'],'feature episode-balanced source label')
        with np.load(sample['query_file'],allow_pickle=False) as raw:
            require(common.sha256_file(sample['query_file'])==sample['query_sha256'],'raw teacher source SHA')
            require(arrays_digest({k:raw[k] for k in ('cam_top','cam_side','joint_state')})==sample['input_sha256'],'genuine archived pixels/joints')
            require(np.array_equal(raw['label'],raw['teacher_raw_chunk'][1:7]) and np.array_equal(stats.normalize(raw['label']).astype(np.float32),angular['labels'][i]),'raw serving slice and original normalization')
    dense_manifest=common.read_json(Path(cfg['dense_cache'])/'MANIFEST.json')
    dense_groups=sum(v['groups'] for v in dense_manifest['groups'].values() if v['split']=='train')
    trainings={};endpoints={}
    for seed in cfg['seeds']:
        source,pointer=load_checkpoint(cfg['initial'][str(seed)]['run'])
        require(pointer['sha256']==cfg['initial'][str(seed)]['sha256'] and training.optimizer_steps(source['optimizer'])==3200,'original N23 source/AdamW')
        rng=training.ThreeSamplers(seed,cfg['train']['late_rng_offset'],cfg['train']['angular_rng_offset'])
        rng.original.bit_generator.state=source['sampler_rng']['original'];rng.late.bit_generator.state=source['sampler_rng']['late']
        initial_angular_sha=state_digest(rng.angular.bit_generator.state)
        for _ in range(200):
            rng.original.integers(dense_groups,size=64)
            late_indices(old['reset_seeds'],rng.late,192)
            late_indices(angular['reset_seeds'],rng.angular,96)
        expected_sampler_sha=state_digest(rng.state)
        for arm in ('control','candidate'):
            model=f'{arm}_{seed}';path=run/'training'/model
            saved,endpoint=load_checkpoint(path);result=common.read_json(path/'RESULT.json');init=common.read_json(path/'INITIALIZATION.json')
            require(saved['step']==200 and result['updates']==200 and training.optimizer_steps(saved['optimizer'])==3400,'exact200 new updates/3400 AdamW')
            require(result['endpoint_sha256']==endpoint['sha256'] and result['identity']==saved['identity']==f"{cfg['digest']}|{arm}|{seed}",'new endpoint identity')
            require(init['head_sha256']==state_digest(source['head']) and init['optimizer_sha256']==state_digest(source['optimizer']),'matched head/moments initialization')
            require(init['source_sampler_sha256']==init['restored_sampler_sha256']==state_digest(source['sampler_rng']) and init['angular_sampler_sha256']==initial_angular_sha,'source cursors and independent angular seed')
            require(state_digest(saved['sampler_rng'])==result['sampler_sha256']==expected_sampler_sha,'reconstructed200-update three-stream history')
            require(result['angular_contexts']==(96 if arm=='candidate' else 0),'registered supervision mixture arm')
            endpoints[model]=endpoint['sha256'];trainings[model]={'source_sha256':pointer['sha256'],'endpoint_sha256':endpoint['sha256'],'optimizer_before':3200,'optimizer_after':3400,'new_updates':200,'sampler_sha256':expected_sampler_sha}
    rows=[];units=[]
    for cell in cfg['states']:
        source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])[1]
        bank,data=common.episode_unit(cell['bank_run'],'bank',cell['bank_key'])
        require(physical(data,'physical__')==bank['physical_sha256'] and arrays_digest({k:data[k] for k in ('cam_top','cam_side','joint_state')})==bank['input_sha256'],'frozen evaluation bank')
        cut=cell['cut_step']
        for model in cfg['models']:
            row,a=common.episode_unit(run/'evaluation','evaluation',model+'|'+cell['id'])
            require(row['valid'] and row['camera_health_all_valid'] and row['teacher_action_queries']==0,'episode validity/query purity')
            require(row['model']==model and row['state_id']==cell['id'] and row['endpoint_sha256']==endpoints[model],'evaluated endpoint/state')
            require(row['initial_state_sha256']==cell['initial_state_sha256']==physical(a,'initial_physical__'),'full independently archived initial physics')
            require(row['cut_physical_sha256']==bank['physical_sha256']==physical(a,'cut_physical__') and row['first_policy_input_sha256']==bank['input_sha256'],'full cut and first banked policy input pairing')
            require(np.array_equal(a['action_xy'][:cut],source['action_xy'][:cut]),'source prefix actions')
            for k in ('dxy','yaw_error_deg','block_xy','target_xy','ee_xy','joint_state'):
                require(np.allclose(a[k][:cut+1],source[k][:cut+1],atol=cfg['prefix_tolerance'],rtol=0),'prefix dynamics:'+k)
            action=lane_provenance.reconcile(a)
            require(action['matches'] and np.array_equal(a['captured_replan_steps'],np.arange(0,len(a['action_xy']),6)),'raw student H6 execution')
            require(row['steps']==len(a['action_xy']) and len(a['dxy'])==row['steps']+1 and row['steps']<=cut+400,'fixed continuation/time indexing')
            successes=np.flatnonzero((a['dxy']<=.015)&(a['yaw_error_deg']<=5))
            require(bool(len(successes))==row['success'] and (not len(successes) or int(successes[0])==row['steps']),'physical success/termination')
            require(len(row['camera_receipts'])==len(a['captured_replan_steps']),'camera receipt count')
            require(all(v['healthy'] and v['std']>=cfg['camera_health']['min_std_uint8'] and v['zero_fraction']<=cfg['camera_health']['max_zero_fraction'] for frames in row['camera_receipts'] for frame in frames for v in frame.values()),'served camera health')
            rows.append(row);units.append({'model':model,'state_id':cell['id'],'success':row['success'],'steps':row['steps'],
                'final_distance_mm':float(a['dxy'][-1]*1000),'final_yaw_deg':float(a['yaw_error_deg'][-1]),'raw_action_error':action['max_abs_error']})
    reading=config.decide(cfg,rows);result=common.read_json(run/'RESULT.json')
    require(result['reading']==reading and result['episodes']==12 and result['teacher_action_queries']==0 and result['new_reset_states']==0,'registered complete aggregate')
    require({(r['state_id'],r['model']):r for r in rows}=={(r['state_id'],r['model']):r for r in result['rows']},'aggregate raw rows')
    budgets={name:common.read_json(Path(item['run'])/'budget_ledger.json') for name,item in state['stages'].items()}
    require(all(b['hard_time_cap'] is False and b['spent_seconds']>=0 for b in budgets.values()),'advisory timing provenance')
    report={'status':'PASS','run':str(run),'contract_digest':cfg['digest'],'feature_contexts':104,'executed_supervision_lanes':616,
        'training_updates':800,'trainings':trainings,'episodes_verified':12,'units':units,'reading':reading,'budgets':budgets,
        'teacher_action_queries':0,'new_reset_states':0,'scope':cfg['scope'],'elapsed_time_policy':'advisory',
        'limits':'All three states are previously used development material; no independent transfer, confirmation or novelty. Later input pixels have receipts, not a newly collected complete RGB dataset.'}
    common.write_json(OUT/'N27_RAW_AUDIT.json',report)
    lines=['# N27: matched angular supervision on known states','',f"Registered reading: **{reading['reading']}**. {reading['rule']}.",'',
        'Two complete successful teacher recoveries supplied104 genuine archived contexts and616 executed action lanes. Four new equal-update trainings cloned the corresponding N23 masked source model/AdamW/RNG and both source sampler cursors. All actual AdamW counters advanced3200->3400; three-stream sampling histories were independently reconstructed. Candidate substitutes96 of192 old late contexts with source-balanced angular supervision at unchanged384-context batches.','',
        '| State | Endpoint | Success | Steps | Final distance mm | Final yaw deg |','|---|---|---|---:|---:|---:|']
    lines += [f"| {u['state_id']} | {u['model']} | {u['success']} | {u['steps']} | {u['final_distance_mm']:.2f} | {u['final_yaw_deg']:.2f} |" for u in units]
    lines += ['',f"Registered work:800 new updates,12/12 valid H6 continuations,zero new teacher sampling or reset selection. Accounted stage elapsed time:{sum(b['spent_seconds'] for b in budgets.values()):.2f}s, advisory. It is not GPU-only cost.",'',
        'The audit verifies archived source pixels/labels/masks/normalization, source and new endpoint identities, actual optimizer counters and sampler histories, full initial/cut physical arrays, matched banked first inputs, source prefixes, raw actions, camera health, physical termination and the unchanged complete decision rule. All outcomes remain.','',
        'These are known supervised/development states, including the earlier retention state. Local recovery is not evidence of generalization, independent confirmation or novelty. A positive reading only admits a separately planned development transfer question; a null closes this exact mixture/update version without extra seeds, updates or evaluation retries.','']
    (OUT/'N27_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print({'status':'PASS','reading':reading,'episodes':12,'updates':800})
    return report


if __name__=='__main__':audit()
