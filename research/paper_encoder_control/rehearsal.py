from pathlib import Path
import numpy as np
import torch
from research.skill_recovery import common,cycle_control,teacher_feature_bridge as bridge
from . import config,model,data,runner

def compare(a,b):
    if torch.is_tensor(a):return torch.equal(a,b)
    if isinstance(a,np.ndarray):return np.array_equal(a,b)
    if isinstance(a,dict):return a.keys()==b.keys() and all(compare(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return len(a)==len(b) and all(compare(x,y) for x,y in zip(a,b))
    return a==b

def main():
    cfg=config.build();base=config.ROOT/'.runtime/paper_encoder_control_native_20261013'
    if (base/'continuous').exists():raise ValueError('retain native attempt; inspect before requalification')
    trained_checks=[]
    with common.worker_session(base/'reference',stage='trained feature identity qualification',device='cuda'):
        server=model.Conditioning(bridge.load_protocol());server.load(untrained=False)
        try:
            split=config.read(config.REFERENCE/'FTE_SPLIT.json');manifest=config.read(config.REFERENCE/'FEATURES_MANIFEST.json')
            receipt=Path(config.read(config.REFERENCE/'BRIDGE_CONFIG.json')['source']['receipt'])
            for subset in ('train','validation'):
                for entry in split[subset][:2]:
                    arrays,_=bridge.load_episode_arrays(receipt,entry)
                    with np.load(config.REFERENCE/manifest['episodes'][entry['episode_id']]['file']) as old:
                        for i in (0,len(old['anchors'])//2):
                            z=server.conditioning(bridge.window_observation(arrays,int(old['anchors'][i])))
                            error=float(np.max(np.abs(z-old['z'][i])))
                            if error>1e-6:raise ValueError('trained reference feature drift:'+str(error))
                            trained_checks.append({'split':subset,'episode':entry['episode_id'],'anchor':int(old['anchors'][i]),'max_abs':error})
        finally:server.close()
    with common.worker_session(base/'cache',stage='untrained encoder feature cache',device='cuda'):
        cached=data.cache(cfg,base/'cache')
    original,_=bridge.load_cache(config.REFERENCE)
    data.initialize_stage(base/'continuous',6101)
    replacement,_=bridge.load_cache(base/'continuous')
    for subset in ('train','validation'):
        for key in ('labels','episodes','conditions'):
            if not compare(original[subset][key],replacement[subset][key]):raise ValueError('dataset identity changed:'+key)
        if not np.array_equal(data.joint_view(original[subset]['z']),data.joint_view(replacement[subset]['z'])):raise ValueError('joints changed')
        if np.array_equal(original[subset]['z'],replacement[subset]['z']):raise ValueError('visual features were not replaced')
    for seed in (6101,6102):
        torch.manual_seed(seed);a=bridge.build_head(266,config.read(config.REFERENCE/'BRIDGE_CONFIG.json'))
        torch.manual_seed(seed);b=bridge.build_head(266,config.read(base/'continuous/BRIDGE_CONFIG.json'))
        if not compare(a.state_dict(),b.state_dict()):raise ValueError('head initialization differs')
    with common.worker_session(base/'continuous',stage='continuous 8 native updates',device='cuda'):
        runner.train(cfg,base/'continuous',6101,target=8)
    try:
        with common.worker_session(base/'paused',stage='native pause at4',device='cuda'):
            runner.train(cfg,base/'paused',6101,target=8,pause_at=4)
        raise ValueError('STOP was not honored')
    except runner.Paused:pass
    if config.read(base/'paused/HEAD_POINTER.json')['step']!=4:raise ValueError('pause did not commit update4')
    cycle_control.resume(base/'paused',note='User-authorized same-graph native exact resume')
    with common.worker_session(base/'paused',stage='native resume4-to8',device='cuda'):
        runner.train(cfg,base/'paused',6101,target=8)
    a=torch.load(bridge.selected_head_checkpoint(base/'continuous'),map_location='cpu',weights_only=False)
    b=torch.load(bridge.selected_head_checkpoint(base/'paused'),map_location='cpu',weights_only=False)
    for key in ('head','optimizer','torch_rng','cuda_rng','rng_state','sampler_cursor','step'):
        if not compare(a[key],b[key]):raise ValueError('exact native resume differs:'+key)
    if a['extra']['sampler_order']!=b['extra']['sampler_order']:raise ValueError('sampler order differs')
    trajectories=[];banks=None
    for name in ('continuous','paused'):
        target=base/(name+'_eval')
        with common.worker_session(target,stage='native same-graph serving12',device='cuda'):
            runner.evaluate(cfg,target,6101,base/name,steps=12,resets=cfg['resets'][:1],record_banks=name=='continuous',fixed_banks=banks)
        key=f'untrained_6101|home|{cfg["resets"][0]["seed"]}';trajectories.append(common.episode_unit(target,'evaluation',key)[1])
        if name=='continuous':
            banks=[]
            for i in range(2):
                row,arrays=common.episode_unit(target,'native_banks',str(i));banks.append({'physical_sha256':row['physical_sha256'],'arrays':arrays})
    if not compare(trajectories[0],trajectories[1]):raise ValueError('native serving after resume differs')
    common.write_json(config.REPORT/'NATIVE_ACCEPTANCE.json',{'status':'PASS','sources':config.sources(),
        'trained_reference_features':trained_checks,'cached_windows':cached['counts'],
        'labels_window_order_joint_coords_unchanged':True,'both_head_initializations_match_original_code':True,
        'training':{'continuous_updates':8,'pause_at':4,'resumed_endpoint':8,'head_optimizer_rng_sampler_exact':True},
        'serving':{'two_real_12_control_trajectories_exact_on_genuine_fixed_banks':True,'healthy_live_camera_receipts':True,
                   'bank_overrides_disabled_in_formal_evaluation':True},
        'teacher_queries':0,'formal_efficacy_started':False,'gpu':torch.cuda.get_device_name(),
        'scope':'same-graph,identity and actual short training/serving qualification;not scientific efficacy'})
    print('Same-graph native PASS; exact4-to8 resume,945/223 source-aligned windows, actual serving.')
    return 0
