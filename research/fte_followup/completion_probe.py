"""Finish plan A's contact-stage reporting and the optional physical visual probe."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT),str(ROOT/'src')]
from research.skill_recovery import common, deployment_fit as fit, teacher_feature_bridge as bridge

DEFAULT_RUN = ROOT/'runs/deployment_fit_contact_20261008'
ORIGINAL = ROOT/'runs/deployment_fit_20261007/DEPLOYMENT_FIT_DIAGNOSIS.json'
METADATA = ROOT/'reports/fte_plan_completion_20261008/A_CONTACT_METADATA.json'


def grouped_metrics(prediction, target, mask, phases):
    result = {}
    for phase in sorted(set(phases)):
        indices = [index for index,value in enumerate(phases) if value==phase]
        result[phase] = {'windows':len(indices), 'metrics':common.action_error_metrics(
            prediction[indices],target[indices],mask[indices])}
    return result


def contact_report(run,budget):
    import torch
    original = common.read_json(ORIGINAL)
    metadata = common.read_json(METADATA)
    if metadata['source_diagnosis_sha256'] != common.sha256_file(ORIGINAL):
        raise ValueError('original diagnosis drift')
    bundle = common.load_bundle()
    datasets = {name:common.RecoveryWindowDataset(bundle,bundle[name+'_ids'],
        [tuple(window) for window in original['windows'][name]]) for name in ('train','validation')}
    out = {'schema':'deployment-contact-report-v1','status':'PARTIAL',
           'source_diagnosis_sha256':common.sha256_file(ORIGINAL),
           'contact_metadata_sha256':common.sha256_file(METADATA),
           'contact_scope':metadata['definition'],'models':{}}
    run = Path(run)
    for name,info in original['models'].items():
        config = common.read_json(ROOT/'runs/rbc_spatial_seed5101_dc1b878fffb6/config_used.json') if name=='rbc' else None
        adapter = fit.build_adapter(name,info['kind'],device='cuda',checkpoint=info['checkpoint'],config=config)
        model = adapter['model']
        snapshot = {key:value.detach().cpu().clone() for key,value in model.state_dict().items()}
        out['models'][name] = {}
        for split in ('train','validation'):
            windows = [tuple(window) for window in original['windows'][split]]
            dataset = datasets[split]
            if not windows:
                continue
            phases = [metadata['episodes'][episode]['phases'][anchor] for episode,anchor in windows]
            out['models'][name][split] = {}
            for branch in original['branches']:
                unit_name = f'{name}.{split}.{branch}'
                receipt = run/'units'/f'{unit_name}.json'
                if receipt.exists():
                    out['models'][name][split][branch] = common.read_json(receipt)
                    continue
                if budget.exhausted() or (run/'STOP').exists():
                    common.write_json(run/('BUDGET_EXHAUSTED.json' if budget.exhausted() else 'PAUSE_REQUEST.json'),
                                      {'last_unit':unit_name})
                    common.write_json(run/'CONTACT_STAGE_METRICS.json',out)
                    return out
                started = budget.clock()
                model.load_state_dict(snapshot)
                model.eval()
                if branch=='bn_batch':
                    fit._set_bn_only(model,True)
                elif branch=='bn_recalibrated':
                    fit._set_bn_only(model,True)
                    for _,module in fit.named_model_modules(model):
                        if isinstance(module,torch.nn.BatchNorm2d):
                            module.reset_running_stats()
                            module.momentum=None
                    train_windows = [tuple(window) for window in original['windows']['train']]
                    for index in range(32):
                        start=(index*8)%max(1,len(train_windows)-8)
                        adapter['batch_forward'](datasets['train'].build_batch(train_windows[start:start+8],'cuda'))
                    model.eval()
                hook=fit.BNModeHooks(model)
                predictions,targets,masks=[],[],[]
                batch_size=2 if branch=='bn_batch' else 1
                try:
                    for start in range(0,len(windows),batch_size):
                        batch=dataset.build_batch(windows[start:start+batch_size],'cuda')
                        predictions.append(adapter['batch_forward'](batch)[:,:6])
                        targets.append(batch['expert_actions'][:,:6].cpu().numpy())
                        masks.append(batch['action_mask'][:,:6].cpu().numpy())
                    counts=hook.take()
                finally:
                    hook.remove()
                if (branch=='bn_batch' and counts['bn_eval_observations']) or (
                    branch!='bn_batch' and counts['bn_batch_observations']):
                    raise RuntimeError('contact report BN mode mismatch')
                prediction,target,mask=map(np.concatenate,(predictions,targets,masks))
                overall=common.action_error_metrics(prediction,target,mask)
                old=original['results'][name][split][branch]['metrics']
                deltas={key:abs(overall[key]-old[key]) for key in ('mae_coord_mm','l1_action_mm','l2_action_mm')}
                if max(deltas.values())>.01:
                    raise ValueError(f'same-window diagnostic reproduction mismatch: {unit_name}, {deltas}')
                section={'overall':overall,'original_aggregate_difference_mm':deltas,
                         'per_contact_stage':grouped_metrics(prediction,target,mask,phases),
                         'bn_hooks':counts,'source_checkpoint':info['checkpoint']}
                budget.charge(unit_name,budget.clock()-started)
                common.write_json(receipt,section)
                out['models'][name][split][branch]=section
                common.write_json(run/'heartbeat.json',{'status':'RUNNING','stage':'A contact supplement',
                    'last_unit':unit_name,'updated_utc':common.now_utc()})
                print('Contact metrics committed:',unit_name,flush=True)
    out['status']='COMPLETE'
    common.write_json(run/'CONTACT_STAGE_METRICS.json',out)
    return out


def visual_probe(run,budget):
    from spatial.backend import RealBackend
    from research.fte_followup.e2 import AcceleratedTeacher
    run=Path(run)
    config=common.read_json(bridge.DEFAULT_RUN/'BRIDGE_CONFIG.json')
    split=common.read_json(bridge.DEFAULT_RUN/'FTE_SPLIT.json')
    selected=bridge._select_replay_episodes(split,4)
    student=bridge.FTE6Server(config,bridge.selected_head_checkpoint(bridge.DEFAULT_RUN),device='cuda',run_dir=bridge.DEFAULT_RUN)
    teacher=AcceleratedTeacher()
    backend=RealBackend('cuda')
    rows=[]
    try:
        for entry in selected:
            saved=common.episode_unit(run,'visual',entry['episode_id'])
            if saved:
                rows.append(saved[0])
                continue
            if budget.exhausted() or (run/'STOP').exists():
                common.write_json(run/('BUDGET_EXHAUSTED.json' if budget.exhausted() else 'PAUSE_REQUEST.json'),
                                  {'stage':'physical visual probe'})
                return {'status':'PARTIAL','rows':rows}
            started=budget.clock()
            observations,outputs={},{}
            for delta in (0.,-.01,.01):
                condition=common.condition_for_cell(entry['condition'])
                observation=backend.reset(condition,int(entry['reset_seed']))
                backend.env.model.body_pos[backend.env.sign_body,0]+=delta
                backend.mj.mj_forward(backend.env.model,backend.env.data)
                observation=backend.env.get_observation()
                truth=backend.truth(observation)
                observations[str(delta)]={'joint_state':truth['joint_state'].copy(),
                    'target_xy':truth['target_xy'].copy(),'block_xy':truth['block_xy'].copy(),
                    'qpos':backend.env.data.qpos.copy(),'top':np.asarray(observation['cam_top']).copy(),
                    'side':np.asarray(observation['cam_side']).copy()}
                teacher.begin_episode(1000000+int(entry['reset_seed']))
                window=[observation,observation]
                outputs[str(delta)]={'fte6':student.chunk(window),'teacher_ddim25':teacher.chunk(window)}
            baseline=observations['0.0']
            row={'episode_id':entry['episode_id'],'seed':entry['reset_seed'],'conditions':[]}
            for key in ('-0.01','0.01'):
                assert np.array_equal(observations[key]['joint_state'],baseline['joint_state'])
                assert np.array_equal(observations[key]['block_xy'],baseline['block_xy'])
                row['conditions'].append({'target_x_shift_m':float(key),'joint_state_unchanged':True,
                    'rgb_top_changed':bool(np.any(observations[key]['top']!=baseline['top'])),
                    'action_delta_l2_mean_mm':{name:float(np.linalg.norm(outputs[key][name]-outputs['0.0'][name],axis=-1).mean()*1000)
                                             for name in outputs[key]}})
            arrays={f'{key}|{name}':value for key,data in observations.items() for name,value in data.items()}
            arrays.update({f'{key}|action_{name}':value for key,data in outputs.items() for name,value in data.items()})
            common.episode_unit(run,'visual',entry['episode_id'],row=row,arrays=arrays)
            budget.charge('visual-pair',budget.clock()-started)
            rows.append(row)
    finally:
        student.teacher.close()
        teacher.close()
        backend.close()
    result={'schema':'physical-visual-response-probe-v1','status':'COMPLETE','rows':rows,
        'scope':'plan section 8: physically valid target shifts with identical joints/object; no rollout or visual-pose bottleneck proof',
        'teacher_sampler':'DDIM-25; the same sampling seed at each paired target shift'}
    common.write_json(run/'VISUAL_RESPONSE.json',result)
    return result


def main(argv=None):
    args_list=list(sys.argv[1:] if argv is None else argv)
    if common.detach_entry('research.fte_followup.completion_probe',args_list,DEFAULT_RUN):
        return 0
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['contact','visual'])
    parser.add_argument('--run',default=str(DEFAULT_RUN))
    parser.add_argument('--user-note',required=True)
    args=parser.parse_args(args_list)
    with common.worker_session(args.run,stage='plan-'+args.command,device='cuda'):
        contract={'module_sha256':common.sha256_file(__file__),'source_diagnosis':common.sha256_file(ORIGINAL),
                  'contact_metadata':common.sha256_file(METADATA),'command':args.command}
        config_path=Path(args.run)/f'{args.command.upper()}_CONFIG.json'
        if config_path.exists() and common.read_json(config_path)!=contract:
            raise ValueError('frozen supplementary report contract drift')
        if not config_path.exists():
            common.write_json(config_path,contract)
        budget=common.StageBudget(args.run,args.command,.25,bridge.digest(contract),args.user_note,'plan-'+args.command)
        result=contact_report(args.run,budget) if args.command=='contact' else visual_probe(args.run,budget)
        print(result['status'],flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
