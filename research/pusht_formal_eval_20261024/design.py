"""Prospective fixed384 baseline matrix, independent of ACT-TIME interventions."""
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[2]
INTERFACE=ROOT/'plans/pusht_formal_act_20261022/OUTPUT_CONTRACT.json'
CONDITIONS=('home','target_x_p030')


def matrix():
    interface=json.loads(INTERFACE.read_bytes());e=interface['experiment']
    if e['evaluation_root_ids']!=list(range(2036103200,2036103248)):
        raise ValueError('Frozen evaluation roots changed')
    rows=[]
    for root in e['evaluation_root_ids']:
        for condition in CONDITIONS:
            for model in e['model_order']:
                rows.append(dict(id=f"{root}/{condition}/{model['id']}",root=root,condition=condition,
                                 model_id=model['id'],dose=model['dose'],optimization_seed=model['seed']))
    if len(rows)!=384 or len({r['id'] for r in rows})!=384:raise ValueError('Fixed384 matrix differs')
    return rows


def specification():
    return dict(status='PROSPECTIVE_DESIGN_MODEL_INPUTS_UNBOUND',
        authority='USER_STANDING_EXPERIMENT_AUTHORIZATION_20261016; existing four-model384 output contract',
        output_interface_sha256=hashlib.sha256(INTERFACE.read_bytes()).hexdigest(),
        units=matrix(),selected_step=5000,paired_initial_state='Identical native snapshot AND camera pixels within root/condition across four models',
        serving=dict(chunk_size=16,executed_prefix=6,temporal_ensemble=False,model_eval_mode=True),
        max_controls=1000,success_rule='FIRST_POSE_REACH_DXY_LE015_YAW_LE5',
        initial_success_policy='INVALID_INITIAL; retain denominator and withhold confirmatory inference',
        inference_seed_formula='root+1000000+7101',
        metric_scope='Pose-reaching success; does not claim ten-control sustained placement. Expert hold10 remains a data qualification criterion.',
        primary_contrast='target_x_p030 success: mean over two registered optimization seeds of 96 minus24, then mean over48roots',
        secondary_contrasts=['home:96minus24','dose contrast on shift minus dose contrast on home'],
        statistical_unit='root',independent_roots=48,episode_denominator=384,
        training_seed_scope='Conditional on registered seeds7101 and7102; not population-level training-seed uncertainty',
        incomplete_policy='No confirmatory interval with UNKNOWN,NOT_RUN,INVALID_INITIAL,missing,duplicate or foreign rows; preserve384 denominator',
        bootstrap=dict(resample='48 entire root vectors with replacement',draws=10000,seed=2036103299,interval='percentile95'),
        unresolved_before_freeze=['Bind all4final5000 archive/capsule/manifest identity chains',
          'Qualify actual four-model neural-native caller using this explicit pose-reaching rule',
          'Bind provider OPEN/COMMIT transport and exact continuation for this384 scope'])


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args()
    out=Path(a.output).resolve();out.relative_to(ROOT);out.parent.mkdir(parents=True,exist_ok=True)
    with out.open('x',encoding='utf8') as f:json.dump(specification(),f,indent=2);f.write('\n')
