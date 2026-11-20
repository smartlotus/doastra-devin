"""Recompute paired supervision from committed raw arrays, without inference."""
import numpy as np
from research.skill_recovery import common,teacher_feature_bridge as bridge
from research.rotation_reference.runner import arrays_digest
from research.local_policy_edit.model import Patch
from research.action_effect.data import progress_value
from research import lane_provenance
from . import config


def fields(a,prefix):
    return {k[len(prefix):]:v for k,v in a.items() if k.startswith(prefix)}


def check_branch(cfg,cell,row,a,bank_row,bank,cache,source):
    cut=cell['cut_step'];n=len(a['action_xy']);length=n-cut
    assert row['valid'] and row['contract_digest']==cfg['digest']
    assert n==row['steps'] and 1<=length<=6 and length==row['continuation_controls']
    assert lane_provenance.reconcile(a)['matches']
    assert np.array_equal(a['action_xy'][:cut],source['action_xy'][:cut])
    assert arrays_digest(fields(a,'initial_physical__'))==cell['initial_state_sha256']==row['initial_state_sha256']
    assert arrays_digest(fields(a,'cut_physical__'))==bank_row['physical_sha256']==row['cut_physical_sha256']
    for k,v in fields(bank,'physical__').items():assert np.array_equal(a['cut_physical__'+k],v)
    assert row['first_policy_input_sha256']==bank_row['input_sha256']
    assert np.array_equal(a['conditioning'],cache['z'])
    assert np.array_equal(a['proposal_normalized'],cache[row['arm']])
    assert np.array_equal(a['proposal_xy'],cache[row['arm']+'_out'])
    assert np.array_equal(a['action_xy'][cut:],a['proposal_xy'][:length])
    assert np.array_equal(a['executed_mask'],np.arange(6)<length)
    d=np.linalg.norm(a['block_xy']-a['target_xy'],axis=1)
    assert np.allclose(d,a['dxy'],rtol=0,atol=1e-12)
    hits=np.flatnonzero((d<=.015)&(a['yaw_error_deg']<=5))
    assert bool(len(hits))==row['success']
    assert (len(hits) and hits[0]==n) or (not len(hits) and length==6)
    assert all(v['healthy'] for fs in row['camera_receipts'] for f in fs for v in f.values())
    assert row['teacher_queries']==row['optimizer_updates']==row['online_model_forwards']==0
    label=float(progress_value(d[-1],a['yaw_error_deg'][-1])-progress_value(d[cut],a['yaw_error_deg'][cut]))
    assert np.isfinite(label) and abs(label-row['label'])<1e-10
    return label


def main():
    cfg=config.load();config.validate(cfg);run=config.RUN;er=run/'collection'
    state=common.read_json(run/'PIPELINE_STATE.json')
    assert state['status']=='COMPLETE' and not common.owner_alive(run) and not common.owner_alive(er)
    assert common.sha256_file(run/'RESULT.json')==state['result_sha256']
    assert common.sha256_file(er/'RESULT.json')==state['stages']['collection']['sha256']
    result=common.read_json(er/'RESULT.json');assert result['contract_digest']==cfg['digest']
    with np.load(cfg['patch_file'],allow_pickle=False) as f:patch_data={k:f[k] for k in f.files}
    stats=bridge.ActionStats(common.read_json(cfg['action_stats']));records=[];xs=[];ys=[];rows=[]
    for cell in cfg['cells']:
        br,ba=common.episode_unit(er/'banks'/cell['id'],'bank',cell['id'])
        cr,ca=common.episode_unit(er,'proposals',cell['id'])
        sr,source=common.episode_unit(cell['source_run'],cell['source_stage'],cell['source_key'])
        assert config.select_cut(source)==(cell['cut_step'],cell['phase'])
        assert arrays_digest({k:ba[k] for k in ('cam_top','cam_side','joint_state')})==br['input_sha256']==cr['input_sha256']
        assert arrays_digest(fields(ba,'physical__'))==br['physical_sha256']==cr['physical_sha256']
        assert arrays_digest(fields(ba,'initial_physical__'))==cell['initial_state_sha256']==sr['initial_state_sha256']
        assert all(v['healthy'] for frame in br['camera_health'] for v in frame.values())
        assert cr['contract_digest']==cfg['digest'] and cr['base_sha256']==cfg['base'][str(cell['actor_seed'])]['sha256']
        assert cr['gpu']['device']=='cuda:0' and 'RTX 5060' in cr['gpu']['name']
        patch=Patch(patch_data,cell['actor_seed']);residual,info=patch.apply(ca['z'],ca['base'],'ungated')
        assert np.array_equal(residual,ca['residual']) and info==cr['residual_info']
        labels=[];arrays=[];x=[]
        for arm in cfg['arms']:
            assert np.array_equal(stats.unnormalize(ca[arm]).astype(np.float32),ca[arm+'_out'])
            row,a=common.episode_unit(er,'paired',cell['id']+'|'+arm)
            assert row['arm']==arm and row['cell_id']==cell['id'] and row['split']==cell['split']
            labels.append(check_branch(cfg,cell,row,a,br,ba,ca,source));arrays.append(a);rows.append(row)
            x.append(np.concatenate([((ca['z'].astype(np.float64)-patch.mean)/patch.scale).astype(np.float32),ca[arm].reshape(12)]))
        cut=cell['cut_step'];h=min(len(a['action_xy'])-cut for a in arrays)
        delta_common=float(progress_value(arrays[1]['dxy'][cut+h],arrays[1]['yaw_error_deg'][cut+h])-progress_value(arrays[0]['dxy'][cut+h],arrays[0]['yaw_error_deg'][cut+h]))
        records.append({**{k:cell[k] for k in ('id','seed','actor_seed','split','phase','cut_step')},'base_label':labels[0],'residual_label':labels[1],
            'difference':labels[1]-labels[0],'common_horizon':h,'common_horizon_difference':delta_common,'historical_pixels_match':br['historical_pixels_match']})
        xs.append(x);ys.append(labels)
    assert len(rows)==result['episodes']==76 and sorted(rows,key=lambda r:(r['cell_id'],r['arm']))==sorted(result['rows'],key=lambda r:(r['cell_id'],r['arm']))
    ledger=common.read_json(er/'budget_ledger.json');calls=common.read_json(er/'CALLS.json')['attempted']
    assert 38<=ledger['bank_attempts']<=42 and 76<=ledger['branch_attempts']<=80 and 38<=calls<=42
    assert calls==result['forward_attempts'] and sum(r['continuation_controls'] for r in rows)<=456
    gpu=common.read_json(er/'GPU_RECEIPTS.json')
    assert gpu and all(g['compute_device']=='cuda:0' and 'NVIDIA' in g['gl_vendor'] and 'RTX 5060' in g['gl_renderer'] for g in gpu)
    path=config.REPORT/'PAIRED_TRANSITIONS.npz'
    np.savez_compressed(path,x=np.asarray(xs,dtype=np.float32),y=np.asarray(ys,dtype=np.float32),
        reset=np.asarray([c['seed'] for c in cfg['cells']]),actor=np.asarray([c['actor_seed'] for c in cfg['cells']]),
        is_train=np.asarray([c['split']=='train' for c in cfg['cells']]),cell_id=np.asarray([c['id'] for c in cfg['cells']]))
    out={'status':'PASS','contract_digest':cfg['digest'],'contexts':38,'episodes':76,'records':records,'ledger':ledger,'forward_attempts':calls,
         'dataset_sha256':common.sha256_file(path),'gpu_receipts':gpu,'teacher_queries':0,'optimizer_updates':0,
         'scope':'selected development common-state contrasts; no trained behavior or independent confirmation'}
    common.write_json(config.REPORT/'RAW_AUDIT.json',out)
    print('Paired action audit PASS:38 contexts,76 branches');return out


if __name__=='__main__':main()
