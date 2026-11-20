"""Complete-run N11 evidence audit; camera metadata is not retroactive raw RGB evidence."""
import csv,json
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.matched_execution_loss import config,training
from research.baseline_stability import training as checkpoint

from research.mainline_result_analysis import verify_row
from research.fte_followup.recovery_validation import paired_effect

def audit():
    cfg=config.load();run=config.RUN;state=common.read_json(run/'PIPELINE_STATE.json')
    if state['status']!='COMPLETE' or common.owner_alive(run) or any(common.owner_alive(p) for p in (run/'training/candidate_6101',run/'training/candidate_6102',run/'evaluation')):raise ValueError('N11 is not complete')
    config.validate(cfg);published=common.read_json(run/'RESULT.json')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256'] or published['contract_digest']!=cfg['digest']:raise ValueError('N11 parent result drift')
    if common.sha256_file(run/'evaluation/RESULT.json')!=state['stages']['evaluation']['sha256']:raise ValueError('N11 evaluation receipt drift')
    files=list((run/'evaluation/units/evaluation').glob('*.json'))
    if len(files)!=cfg['episodes']:raise ValueError('N11 episode count mismatch')
    rows={};summary={};flat=[];chunks={m:[] for m in cfg['models']};windows=0
    for model in cfg['models']:
        for pool,p in cfg['pools'].items():
            values=[]
            for entry in p['resets']:
                key=f'{model}|{pool}|{entry["seed"]}';saved=common.episode_unit(run/'evaluation','evaluation',key)
                if saved is None:raise ValueError('N11 raw unit missing')
                row,arrays=saved;stats=verify_row(row,arrays,model=model,pool=pool,entry=entry)
                receipts=row['camera_receipts']
                if len(receipts)!=len(arrays['captured_replan_steps']) or row['camera_windows']!=len(receipts):raise ValueError('camera receipt count differs from generated chunks')
                for frames in receipts:
                    if len(frames)!=2:raise ValueError('two camera history frames required')
                    for frame in frames:
                        if set(frame)!= {'cam_top','cam_side'}:raise ValueError('camera set mismatch')
                        for value in frame.values():
                            if not value['healthy'] or not np.isfinite([value['std'],value['zero_fraction']]).all() or value['std']<cfg['camera_health']['min_std_uint8'] or value['zero_fraction']>cfg['camera_health']['max_zero_fraction']:
                                raise ValueError('N11 recorded unhealthy camera')
                            if len(value['sha256'])!=64:raise ValueError('camera digest missing')
                if not row['camera_health_all_valid']:raise ValueError('N11 camera validity flag false')
                windows+=len(receipts);values.append(row);chunks[model].append(arrays['captured_predicted_chunks'][0].tobytes())
                flat.append({'model':model,'pool':pool,'reset_seed':entry['seed'],'success':int(row['success']),'stage':row['stage'],
                    'steps':row['steps'],'final_dxy_m':row['final_dxy'],'final_yaw_deg':row['final_yaw_error_deg'],
                    'camera_min_std':row['camera_min_std'],'wall_s':row['wall_s'],**stats})
            label=f'{model}|{pool}';rows[label]=values
            summary[label]={'count':len(values),'successes':sum(r['success'] for r in values),'invalid':0,
                'camera_health_all_valid':True,'min_camera_std':min(r['camera_min_std'] for r in values),
                'failures':dict(__import__('collections').Counter(r['stage'] for r in values if not r['success']))}
            if published['summary'][label]['successes']!=summary[label]['successes']:raise ValueError('N11 summary disagrees with raw evidence')
    effects={str(s):paired_effect(rows[f'control_{s}|F4'],rows[f'candidate_{s}|F4'],bootstrap_seed=cfg['gate']['bootstrap_seed']) for s in cfg['seeds']}
    reading=config.decide(cfg,summary,effects)
    if reading!=published['reading']:raise ValueError('N11 registered reading mismatch')
    ledger=common.read_json(run/'evaluation/budget_ledger.json')
    if ledger['cap_seconds']!=cfg['caps_hours']['evaluation']*3600 or ledger['spent_seconds']>ledger['cap_seconds']:raise ValueError('N11 budget changed/exceeded')
    endpoints={}
    for seed in cfg['seeds']:
        child=run/'training'/f'candidate_{seed}';report=common.read_json(child/'RESULT.json');saved,pointer=checkpoint.load_checkpoint(child)
        expected=f"{cfg['digest']}|execution_aligned|{seed}"
        if saved['identity']!=expected or saved['step']!=3000 or pointer['sha256']!=report['endpoint_sha256']:raise ValueError('N11 candidate endpoint identity mismatch')
        _,initial_sha=training.build_matched_head(cfg,seed,'cpu')
        if initial_sha!=report['initial_parameters_sha256']:raise ValueError('N11 initial reconstruction proof mismatch')
        stage=state['stages'][f'train_{seed}']
        if common.sha256_file(child/'RESULT.json')!=stage['sha256']:raise ValueError('N11 candidate stage receipt drift')
        budget=common.read_json(child/'budget_ledger.json')
        if budget['cap_seconds']!=cfg['caps_hours']['train_each']*3600 or budget['spent_seconds']>budget['cap_seconds']:raise ValueError('N11 candidate budget mismatch')
        control=cfg['controls'][f'control_{seed}'];control_saved,control_pointer=checkpoint.load_checkpoint(control['run'])
        if control_pointer['sha256']!=control['endpoint_sha256'] or control_saved['step']!=3000:raise ValueError('N11 retained control checkpoint drift')
        endpoints[str(seed)]={'candidate_sha256':pointer['sha256'],'control_sha256':control_pointer['sha256'],'initial_reconstruction_sha256':initial_sha,'train_budget':budget}
    if published['training_updates']!=6000:raise ValueError('N11 candidate training count mismatch')
    result={'status':'PASS','contract_digest':cfg['digest'],'episodes_verified':len(flat),'camera_windows_verified_from_receipt_metadata':windows,
            'raw_rgb_for_every_N11_frame_available':False,'first_chunk_unique_count':{m:len(set(v)) for m,v in chunks.items()},
            'endpoints':endpoints,'summary':summary,'contrasts':effects,'reading':reading,'budget':ledger,'scope':cfg['scope'],'postprocessor_sha256':common.sha256_file(__file__)}
    out=common.ROOT/'reports/matched_execution_loss_20261011';out.mkdir(parents=True,exist_ok=True)
    common.write_json(out/'N11_INDEPENDENT_AUDIT.json',result)
    with (out/'N11_EPISODES.csv').open('w',encoding='utf-8',newline='') as file:
        writer=csv.DictWriter(file,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    lines=['# N11: matched-initialization execution-time supervision','',
       'Two execution-aligned candidate heads were trained for3000 fixed updates each; qualified ordinary-supervision control endpoints were retained. Twenty shared states are development data.','',
       '| Model | Pool | Success /10 | Minimum served camera std | Failures |','|---|---|---:|---:|---|']

    for label,v in summary.items():
        model,pool=label.split('|');lines.append(f"| {model} | {pool} | {v['successes']} | {v['min_camera_std']:.2f} | {json.dumps(v['failures'])} |")
    lines+=['','## Registered reading','',f"**{reading['reading']}**. {reading['rule']}",'','## Qualification','',
       'N9 reproduced black-frame corruption and validated the owned-context teardown repair with stored raw RGB.',
       'N11 checks every served window before inference and records its hashes/statistics. This audit verifies those',
       'receipts, action provenance and final physical success; N11 did not store every full RGB frame, so their image',
       'statistics cannot all be independently recomputed from pixel arrays. The frozen guarded worker is the evidence for those checks.',
       'Initial matching is deterministic reconstruction of pinned seeded code, not a recovered original control step-zero archive. The objective changes gradient allocation and scale. Historical outputs remain unchanged.',
       'The retained pools are development data; two optimizer seeds and a low eligibility threshold do not establish a method or novelty.','']
    (out/'N11_RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    print(json.dumps({'status':'PASS','episodes_verified':len(flat),'reading':reading,'first_chunk_unique_count':result['first_chunk_unique_count']}));return result

if __name__=='__main__':audit()
