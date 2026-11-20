"""Recompute fixed decisions and compare complete paired training receipts."""
import numpy as np
from research.skill_recovery import common
from research.baseline_stability.training import load_checkpoint
from research.action_effect.rehearsal import state_equal
from . import config


def main():
    import torch
    cfg=config.load();config.validate(cfg);run=config.RUN
    s=common.read_json(run/'PIPELINE_STATE.json');result=common.read_json(config.REPORT/'RESULT.json')
    assert s['status']=='COMPLETE' and not common.owner_alive(run)
    assert common.sha256_file(run/'RESULT.json')==s['result_sha256']
    assert common.read_json(run/'RESULT.json')['result_sha256']==common.sha256_file(config.REPORT/'RESULT.json')
    assert result['contract_digest']==cfg['digest'] and result['gpu']['device']=='cuda:0' and 'RTX 5060' in result['gpu']['name']
    assert common.sha256_file(config.REPORT/'PREDICTIONS.npz')==result['predictions_sha256']
    initial=[];final=[];counts={}
    for arm in cfg['arms']:
        child=run/arm;assert not common.owner_alive(child)
        r=common.read_json(child/'RESULT.json');end,p=load_checkpoint(child)
        assert r['status']=='COMPLETE' and r['updates']==end['step']==2000
        assert r['contract_digest']==cfg['digest'] and end['identity']==f"{cfg['digest']}|{arm}|{cfg['seed']}"
        assert p['sha256']==r['endpoint_sha256']==result['endpoint_sha256'][arm]
        count=common.read_json(child/'UPDATE_ATTEMPTS.json')['attempted'];assert 2000<=count<=2016 and count==r['attempted_updates']
        assert r['gpu']['device']=='cuda:0' and 'RTX 5060' in r['gpu']['name']
        ptr=common.read_json(child/'INITIAL_CHECKPOINT.json');assert ptr['step']==0 and common.sha256_file(child/ptr['file'])==ptr['sha256']
        initial.append(torch.load(child/ptr['file'],weights_only=False,map_location='cpu'));final.append(end);counts[arm]=count
    for key in ('head','optimizer','sampler_rng','python_rng','numpy_rng','torch_rng','cuda_rng'):
        assert state_equal(initial[0][key],initial[1][key]),key
    assert state_equal(final[0]['sampler_rng'],final[1]['sampler_rng'])
    # Replay only CPU index sampling, not model computation, to verify exact data stream.
    from research.action_effect.model import sample_indices
    with np.load(cfg['dataset'],allow_pickle=False) as original,np.load(cfg['paired_dataset'],allow_pickle=False) as pairs,np.load(config.REPORT/'PREDICTIONS.npz',allow_pickle=False) as p:
        vk=~pairs['is_train'].astype(bool);ov=~original['is_train'].astype(bool)
        for k in ('x','y','reset','actor','cell_id'):assert np.array_equal(p[k],pairs[k][vk]),k
        for k in ('x','y','reset'):assert np.array_equal(p['original_'+k],original[k][ov]),k
        groups=[np.flatnonzero(original['is_train'].astype(bool)&(original['reset']==sid)) for sid in cfg['train_resets']]
        rng=np.random.default_rng(cfg['seed'])
        for _ in range(2000):sample_indices(rng,groups,96);rng.integers(32,size=16)
        assert state_equal(rng.bit_generator.state,final[0]['sampler_rng'])
        y=p['y'].astype(np.float64);delta=y[:,1]-y[:,0];info=np.abs(delta)>=.001;metrics={};records=[]
        for arm in cfg['arms']:
            a=p[arm+'_prediction'].astype(np.float64);assert np.isfinite(a).all();dp=a[:,1]-a[:,0]
            metrics[arm]={'rmse':float(np.sqrt(np.mean((dp-delta)**2))),'correct':int(((np.sign(dp)==np.sign(delta))&info).sum())}
            reported=result['reading']['metrics'][arm]
            assert metrics[arm]['rmse']==reported['pair_difference_rmse'] and metrics[arm]['correct']==reported['correct_informative_signs']
            op=p[arm+'_original_prediction'].astype(np.float64);oy=p['original_y'].astype(np.float64)
            per=[]
            for sid in cfg['validation_resets']:
                sel=p['original_reset']==sid;per.append(float(np.sqrt(np.mean((op[sel]-oy[sel])**2))))
            assert abs(np.mean(per)-result['original_validation'][arm]['macro_rmse'])<1e-6
        enough=info.sum()>=3 and len(set(p['reset'][info].tolist()))>=2
        passed=enough and metrics['differential']['rmse']<metrics['pointwise']['rmse'] and metrics['differential']['correct']>metrics['pointwise']['correct']
        verdict='offline_paired_difference_signal' if passed else 'offline_paired_difference_not_established'
        assert verdict==result['reading']['reading']
        for i in range(6):
            records.append({'cell_id':str(p['cell_id'][i]),'reset':int(p['reset'][i]),'actor':int(p['actor'][i]),'true_difference':float(delta[i]),
                'informative':bool(info[i]),**{arm+'_difference':float(p[arm+'_prediction'][i].astype(np.float64)[1]-p[arm+'_prediction'][i].astype(np.float64)[0]) for arm in cfg['arms']}})
    out={'status':'PASS','contract_digest':cfg['digest'],'reading':verdict,'attempted_updates':counts,'matched_initial_state':True,
        'identical_sampling_verified':True,'metrics':metrics,'records':records,'scope':cfg['scope']}
    common.write_json(config.REPORT/'RAW_AUDIT.json',out);print(out);return out


if __name__=='__main__':main()
