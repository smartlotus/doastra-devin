"""Four fresh fixed endpoints,80 complete home episodes and four known-retention branches."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.privileged_native_cut import native
from research.fte_followup.recovery_validation import paired_effect
from research.synchronized_visual_capture.worker import make_backend,release
from . import config,models,rollouts

def statistics(c,rows,retained):
    if set(rows)!=set(c['models']) or any(len(v)!=20 for v in rows.values()):raise ValueError('complete80-episode matrix required')
    if any(not r['valid'] for values in rows.values() for r in values):raise ValueError('technical invalidity is not task failure')
    roots=None
    for model,values in rows.items():
        ids={r['root_seed'] for r in values}
        if len(ids)!=20 or (roots is not None and roots!=ids):raise ValueError('unique identical20 paired roots required')
        roots=ids
    summary={model:dict(successes=sum(r['success'] for r in values),count=20) for model,values in rows.items()}
    effects={str(seed):paired_effect(rows[f'control_{seed}'],rows[f'candidate_{seed}'],c['bootstrap_seed']) for seed in (6101,6102)}
    if set(retained)!=set(c['models']):raise ValueError('four known-retention outcomes required')
    baseline=all(summary[f'control_{s}']['successes']>=4 for s in (6101,6102))
    retention=all(retained[f'candidate_{s}']['success'] for s in (6101,6102))
    signal=all(effects[str(s)]['success_count_difference']>=2 for s in (6101,6102))
    reading='BASELINE_LIMITED' if not baseline else 'KNOWN_RETENTION_DAMAGE' if not retention else (
        'HOME_DEVELOPMENT_RESOURCE_SIGNAL' if signal else 'HOME_DEVELOPMENT_GAIN_NOT_ESTABLISHED_CLOSE_VERSION')
    return dict(summary=summary,effects=effects,known_retention={m:r['success'] for m,r in retained.items()},
        reading=reading,baseline_qualified=baseline,known_retention_preserved=retention,
        development_signal=bool(baseline and retention and signal),
        descriptive_macro_difference_pp=float(np.mean([v['difference_pp'] for v in effects.values()])),
        scope='Two optimizer descendants share the20home roots and one corrective cohort. Pointwise paired-root intervals do not cover training-cohort variability. No spatial/independent confirmation or broad retention claim.')

def retained_packet(c):
    receipt=config.ROOT/c['retention']['.json']['path']
    _,a=common.episode_unit(receipt.parents[2],'native_entries','retention870')
    packet=native.from_arrays(a)
    if packet['current_step']!=870:raise ValueError('exact known870 native entry required')
    return packet

def run(c,ledger,training,pool,backend_factory=make_backend,student_factory=models.FixedStudent,release_backend=release,restore_callback=None):
    path=ledger.run/'EVALUATION_RESULT.json'
    if path.exists():
        result=common.read_json(path)
        if result['contract_digest']!=c['digest']:raise ValueError('foreign evaluation result')
        return result
    if pool['status']!='COMPLETE' or len(pool['accepted'])!=20:raise ValueError('twenty model-blind initial states required')
    backend=None;student=None;all_rows={};retentions={};retention=retained_packet(c)
    try:
        for index,model in enumerate(c['models']):
            values=[];info=training[model];folder=ledger.run/'training'/model
            def get_backend():
                nonlocal backend
                if backend is None:
                    ledger.reserve(backends=1);backend,gpu=backend_factory();common.write_json(ledger.run/'EVALUATION_GPU.json',gpu)
                return backend
            def get_student():
                nonlocal student
                if student is None:student=student_factory(c,folder,info['endpoint_sha256'],3800,ledger)
                return student
            try:
                for entry in (pool['accepted'] if index%2==0 else list(reversed(pool['accepted']))):
                    case=dict(key='evaluation|'+model+'|'+str(entry['root_seed']),phase='evaluation',model=model,
                        root_seed=entry['root_seed'],start_step=0,limit=1000,endpoint_sha256=info['endpoint_sha256'],
                        initial_state_sha256=entry['initial_state_sha256'])
                    unit=common.episode_unit(ledger.run,'rollouts',case['key'])
                    if unit:row,a=unit;rollouts.data.validate_rollout(c,case,row,a)
                    else:
                        ledger.phase('evaluation')
                        _,a=common.episode_unit(ledger.run,'initials','pool|'+str(entry['root_seed']))
                        row,_=rollouts.run(c,ledger,case,native.from_arrays(a),get_backend(),get_student,
                            **({'restore_callback':restore_callback} if restore_callback else {}))
                    values.append(row)
                all_rows[model]=values
                spec=c['retention_state'];root=int(spec['seed'])
                case=dict(key='retention|'+model+'|'+str(root),phase='retention',model=model,root_seed=root,start_step=870,limit=1000,
                    endpoint_sha256=info['endpoint_sha256'],initial_state_sha256=spec['initial_state_sha256'])
                unit=common.episode_unit(ledger.run,'rollouts',case['key'])
                if unit:row,a=unit;rollouts.data.validate_rollout(c,case,row,a)
                else:
                    ledger.phase('retention');row,_=rollouts.run(c,ledger,case,retention,get_backend(),get_student,
                        **({'restore_callback':restore_callback} if restore_callback else {}))
                retentions[model]=row
            finally:
                if student is not None:student.close();student=None
        result=dict(status='COMPLETE',contract_digest=c['digest'],rows=all_rows,retention_rows=retentions,
            episodes=80,**statistics(c,all_rows,retentions))
        common.write_json(path,result);return result
    finally:
        if student is not None:student.close()
        if backend is not None:release_backend(backend)
