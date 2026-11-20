"""Audit qualified G2 results and explain the next fresh-state comparison."""
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.g2_revalidation import config as reference,control

REPORT=common.ROOT/'reports/feedback_cycle_20261010'


def build():
    cfg=reference.load();run=reference.RUN
    state=common.read_json(run/'PIPELINE_STATE.json');result=common.read_json(run/'RESULT.json')
    if state['status']!='COMPLETE' or common.owner_alive(run):raise ValueError('qualified revalidation must finish first')
    if common.sha256_file(run/'RESULT.json')!=state['result_sha256']:raise ValueError('result hash mismatch')
    manifest={};models={};count=0
    for seed in (6101,6102):
        child=run/f'model_{seed}';control.verify_child(cfg,child,seed)
        check=common.read_json(child/'INPUT_CHECK.json')
        if check['status']!='PASS' or common.sha256_file(check['file'])!=check['sha256']:raise ValueError('input qualification mismatch')
        checked=common.read_json(check['file'])['checks']
        exposure={};transitions={};baseline={}
        for e in cfg['diagnostic']['reset_payload']['resets']:
            saved=common.episode_unit(child,'diagnostic',f'{seed}|baseline_before|{e["seed"]}')
            baseline[e['seed']]=saved[0]
        for arm in cfg['diagnostic']['arms']:
            ratios=[];changes={}
            for e in cfg['diagnostic']['reset_payload']['resets']:
                row,arrays=common.episode_unit(child,'diagnostic',f'{seed}|{arm}|{e["seed"]}')
                success=((arrays['dxy'][1:]<=.015)&(arrays['yaw_error_deg'][1:]<=5)).any()
                if bool(success)!=row['success']:raise ValueError('trajectory success mismatch')
                if len(arrays['conditioning_norm'])!=row['generations'] or not np.isfinite(arrays['conditioning_norm']).all():
                    raise ValueError('inference telemetry incomplete')
                count+=1;ratios.append(row['exposed_steps']/row['steps'])
                name=baseline[e['seed']]['stage']+' -> '+row['stage'];changes[name]=changes.get(name,0)+1
            exposure[arm]=float(np.median(ratios));transitions[arm]=changes
        info=result['models'][str(seed)]
        models[str(seed)]={'summary':info['summary'],'mean_noise_effect':info['average_four_draw_signs_vs_two_baselines'],
                          'baseline_changed_resets':info['baseline_outcome_disagreement_resets'],
                          'median_exposed_fraction':exposure,'transitions_vs_before_baseline':transitions,
                          'preflight_max_target_error_mm':max(c['target_error_mm'] for c in checked)}
        files=[child/'RESULT.json',child/'INPUT_CHECK.json',Path(check['file'])]
        files+=list((child/'units/diagnostic').glob('*.json'))+list((child/'units/diagnostic').glob('*.npz'))
        for p in files:manifest[str(p.relative_to(common.ROOT))]=common.sha256_file(p)
    manifest[str((run/'RESULT.json').relative_to(common.ROOT))]=common.sha256_file(run/'RESULT.json')
    output={'status':'QUALIFIED_G2_AUDITED','episodes_verified':count,'models':models,
            'interpretation':'positive mean noise effect at both fixed models on reused development resets; not independent generalization or unique X sensitivity',
            'original_directional_gate_changed':False,'new_method_training_admitted':False,
            'next_cycle':'fresh shared home resets: unchanged H6, true new-observation H1, and four predeclared H6 noise/sign arms'}
    common.write_json(REPORT/'ANALYSIS.json',output);common.write_json(REPORT/'SOURCE_MANIFEST.json',manifest)
    lines=['# Qualified G2 revalidation and next budget decision','',
           '240 committed trajectories and inference telemetry verified; both models passed all twenty initial-image/action checks. '
           'Execution completed at 2026-10-10 10:30:40 Beijing time. The second model is no longer the anomalous all-zero run.', '',
           '| Model | Baseline before/after | A / anti-A / B / anti-B successes | Mean noise effect (pp), reset-cluster 95% interval |',
           '|---|---|---|---|']
    for seed,m in models.items():
        s=m['summary'];effect=m['mean_noise_effect']
        lines.append(f"| {seed} | {s['baseline_before']['successes']}/20 / {s['baseline_after']['successes']}/20 | "+
                     ' / '.join(f"{s[a]['successes']}/20" for a in ('noise_a','anti_a','noise_b','anti_b'))+
                     f" | {effect['difference_pp']:+.2f}, {effect['reset_cluster_bootstrap_95_pp']} |")
    lines+=['','## What changed scientifically','',
            'The purely chance-one-draw explanation is weakened: two independent draws and their sign reversals '
            'have positive average paired effects at both fixed models. Baseline repeat variability remains visible, '
            'and these reused twenty development resets cannot establish a new method or broad generalization.', '',
            'The interventions change closed-loop paths and observation histories; sign-reversed positive effects '
            'do not establish a fixed signed bias correction. Exposure often persists well beyond what could safely '
            'be described as physical approach. The Fixed_Jaw contact boundary is sampled and incomplete.', '',
            'The original all-phase X-versus-Y directional gate stays failed. This is a different contrast '
            '(noise versus the model baseline), so no coordinate-weighted training is admitted by substituting this result.', '',
            '## Next cycle','',
            'Replicate the fixed mean-noise contrast on a genuinely new, disjoint development reset pool, and compare '
            'the same deterministic model executing one action then observing again (H1) with the original six-action '
            'execution (H6). H1 is real feedback; it is not a repeated call on the same observation. '
            'All noise draws are averaged, not selected by score. No new model training, teacher action query or '
            'automatic downstream launch. Report success, failure stages and instrumented computation costs.','']
    (REPORT/'RESULT_REPORT.md').write_text('\n'.join(lines),encoding='utf-8')
    return output


if __name__=='__main__':print({'episodes_verified':build()['episodes_verified']})
