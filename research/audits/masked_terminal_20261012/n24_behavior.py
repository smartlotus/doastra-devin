from collections import Counter
import numpy as np
from research.skill_recovery import common
from research.terminal_development import config

def metrics(row,a):
    d=a['dxy'];y=a['yaw_error_deg'];contact=np.flatnonzero(a['ee_block_contact']);i=int(np.argmin(d))
    late_d=d[min(600,len(d)-1):]
    return {'success':bool(row['success']),'steps':row['steps'],'stage':row['stage'],
        'recorded_contact_steps':len(contact),'first_recorded_contact':int(contact[0]) if len(contact) else None,
        'minimum_distance_mm':float(d[i]*1000),'yaw_at_closest_deg':float(y[i]),'minimum_yaw_deg':float(y.min()),
        'ever_inside_position':bool(np.any(d<=.015)),'ever_inside_yaw':bool(np.any(y<=5)),
        'both_goal_conditions_simultaneous':bool(np.any((d<=.015)&(y<=5))),
        'distance_at_600_mm':float(d[min(600,len(d)-1)]*1000),'yaw_at_600_deg':float(y[min(600,len(y)-1)]),
        'late_distance_span_mm':float((late_d.max()-late_d.min())*1000)}

def analyze():
    cfg=config.load();run=config.RUN;pool=common.read_json(run/'pool/RESULT.json')['resets'];pairs=[];stats={}
    for optimizer_seed in cfg['seeds']:
        cases=[]
        for entry in pool:
            model_cases={}
            for arm in ('control','candidate'):
                model=f'{arm}_{optimizer_seed}'
                row,a=common.episode_unit(run/'evaluation','evaluation',model+'|'+str(entry['seed']))
                model_cases[arm]=metrics(row,a)
            c,b=model_cases['control'],model_cases['candidate']
            outcome='candidate_only' if b['success'] and not c['success'] else 'control_only' if c['success'] and not b['success'] else 'both_success' if b['success'] else 'both_failure'
            cases.append({'optimizer_seed':optimizer_seed,'reset_seed':entry['seed'],'outcome':outcome,**model_cases})
        pairs.extend(cases)
        stats[str(optimizer_seed)]={'pair_outcomes':dict(Counter(c['outcome'] for c in cases)),
            'failed_candidate_stages':dict(Counter(c['candidate']['stage'] for c in cases if not c['candidate']['success'])),
            'failed_candidates_with_recorded_contact':sum(not c['candidate']['success'] and c['candidate']['recorded_contact_steps']>0 for c in cases),
            'failed_candidates_separate_position_and_yaw':sum(not c['candidate']['success'] and c['candidate']['ever_inside_position'] and c['candidate']['ever_inside_yaw'] for c in cases)}
    out=common.ROOT/'reports/terminal_development_20261012'
    common.write_json(out/'N24_BEHAVIOR_READING.json',{'status':'COMPLETE_OFFLINE','pairs':pairs,'statistics':stats,'teacher_action_queries':0,'training_updates':0})
    lines=['# N24 trajectory-level failure reading','','## Discordant pairs','','| Optimizer seed | Reset | Outcome | Control: stage / contact steps / minimum mm | Candidate: stage / contact steps / minimum mm |','|---|---:|---|---|---|']
    for p in pairs:
        if p['outcome'] not in ('candidate_only','control_only'):continue
        c,b=p['control'],p['candidate']
        lines.append(f"| {p['optimizer_seed']} | {p['reset_seed']} | {p['outcome']} | {c['stage']} / {c['recorded_contact_steps']} / {c['minimum_distance_mm']:.2f} | {b['stage']} / {b['recorded_contact_steps']} / {b['minimum_distance_mm']:.2f} |")
    lines+=['','## Full-pool summary','']
    for seed,s in stats.items():lines.append(f"Seed{seed}: {s['pair_outcomes']}; failed masked candidates with frame-end contact={s['failed_candidates_with_recorded_contact']}; failed candidates separately reaching each goal condition={s['failed_candidates_separate_position_and_yaw']}.")
    lines+=['','These metrics use every paired development trajectory, not selected best runs. Contact is the recorded frame-end flag and does not prove force histories or exclude intermediate substep contact. The five discordant pairs explain changed behavior on individual resets; they cannot turn the registered interval misses into transfer evidence. Initial RGB is saved; later frames have camera receipts rather than complete archived pixels, so these trajectories cannot be treated as a ready supervised image dataset.','']
    (out/'N24_BEHAVIOR_READING.md').write_text('\n'.join(lines),encoding='utf-8')
    print(stats)
    print([{'seed':p['optimizer_seed'],'reset':p['reset_seed'],'outcome':p['outcome']} for p in pairs if p['outcome'] in ('candidate_only','control_only')])
    return pairs,stats

if __name__=='__main__':analyze()
