"""Audit the completed run without converting technical anomalies to negative science."""
from pathlib import Path
import hashlib
import numpy as np
from research.skill_recovery import common
from research.p1_closeout.contract import digest
from research.g2_diagnostic import config as old

ROOT = common.ROOT
REPORT = ROOT / 'reports/g2_revalidation_20261010'


def build():
    cfg = old.load(); result = common.read_json(old.RUN / 'RESULT.json')
    state = common.read_json(old.RUN / 'PIPELINE_STATE.json')
    if common.sha256_file(old.RUN / 'RESULT.json') != state['result_sha256']:
        raise ValueError('terminal result checksum changed')
    files = {}; rows = {}; model_audits = {}; golden = {}
    for seed in cfg['diagnostic']['train_seeds']:
        groups = {}; first = []; errors = []; golden[str(seed)] = {}
        for arm in cfg['diagnostic']['arms']:
            groups[arm] = []
            for entry in cfg['diagnostic']['reset_payload']['resets']:
                k = entry['seed']; key = f'{seed}|{arm}|{k}'
                saved = common.episode_unit(old.RUN, 'diagnostic', key)
                if not saved or saved[0]['contract_digest'] != cfg['digest']:
                    raise ValueError('missing/drifted diagnostic receipt')
                row, arrays = saved
                if row['initial_state_sha256'] != entry['initial_state_sha256'] or not row['valid']:
                    raise ValueError('physical reset drift')
                success = ((arrays['dxy'][1:] <= .015) & (arrays['yaw_error_deg'][1:] <= 5)).any()
                if bool(success) != row['success']:
                    raise ValueError('success/trajectory disagreement')
                groups[arm].append(row)
                stem = hashlib.sha256(key.encode()).hexdigest()
                for suffix in ('.json', '.npz'):
                    p = old.RUN / 'units/diagnostic' / (stem + suffix)
                    files[str(p.relative_to(ROOT))] = common.sha256_file(p)
                if arm == 'baseline_before':
                    reference = common.episode_unit(ROOT / f'runs/g2_mechanism_20261009/seed_{seed}', 'mechanism', f'baseline|{k}')
                    if reference[0]['initial_state_sha256'] != entry['initial_state_sha256']:
                        raise ValueError('historical physical state mismatch')
                    if not np.array_equal(reference[1]['joint_state'][0], arrays['joint_state'][0]):
                        raise ValueError('initial joint state mismatch')
                    expected = reference[1]['action_xy'][0]
                    golden[str(seed)][str(k)] = expected.tolist()
                    first.append(arrays['action_xy'][0])
                    errors.append(float(np.abs(expected - arrays['action_xy'][0]).max() * 1000))
        rows[str(seed)] = groups
        model_audits[str(seed)] = {
            'baseline_first_targets_unique': len(np.unique(first, axis=0)), 'resets': len(first),
            'first_action_error_vs_original_g2_mm_median': float(np.median(errors)),
            'first_action_error_vs_original_g2_mm_max': float(np.max(errors)),
            'per_reset_first_action_error_mm': dict(zip(golden[str(seed)], errors)),
            'summary': result['models'][str(seed)]['summary'],
            'average_noise_effect': result['models'][str(seed)]['average_four_draw_signs_vs_two_baselines'],
            'baseline_outcome_disagreement_resets': result['models'][str(seed)]['baseline_outcome_disagreement_resets'],
            'interpretation': 'NO_STABLE_NOISE_GAIN' if seed == 6101 else 'EXECUTION_VALIDITY_UNRESOLVED',
        }
    files[str((old.RUN / 'RESULT.json').relative_to(ROOT))] = common.sha256_file(old.RUN / 'RESULT.json')
    output = {'status': 'OFFLINE_AUDITED', 'episodes_verified': 240, 'models': model_audits,
              'execution_finished': True, 'scientific_two_model_comparison_qualified': False,
              'root_cause': 'unresolved; rendering/conditioning/model-transition lifecycle is a testable suspect, not proven',
              'missing_evidence': 'raw RGB and conditioning vectors were not saved in the completed run',
              'source_manifest_digest': digest(files)}
    common.write_json(REPORT / 'ANALYSIS.json', output)
    common.write_json(REPORT / 'SOURCE_MANIFEST.json', files)
    common.write_json(REPORT / 'GOLDEN_INITIAL_ACTIONS.json', golden)
    (REPORT / 'RESULT_REPORT.md').write_text(
        '# Completed G2 diagnostic: interpretation and technical anomaly\n\n'
        'The run finished all 240 episodes at 2026-10-09 23:56:13 Beijing time. All receipt checksums and '
        'success predicates verify. Raw completion is not qualification of its two-model scientific comparison.\n\n'
        '| Model | Baselines before/after | Noise A / anti-A / B / anti-B | Mean effect, reset-cluster 95% interval |\n'
        '|---|---|---|---|\n| 6101 | 10/20; 10/20 | 11/20; 9/20; 10/20; 13/20 | +3.75 pp [-11.25,20] |\n'
        '| 6102 | 0/20; 0/20 | 0/20; 0/20; 0/20; 0/20 | Not scientifically qualified |\n\n'
        'Seed 6101 has no stable positive effect across the registered draw/sign set. Its baseline totals agree '
        'but two reset outcomes change; trajectory equality holds in only two of twenty baseline pairs. '
        'Thus equal aggregate scores do not imply exact trajectory replay. Do not select anti-B as the winning method.\n\n'
        'At all twenty resets seed 6101 matches its original G2 first action exactly. Seed 6102 instead gives '
        'one identical first target across all twenty distinct physical resets; its median/max difference '
        'from the original G2 first action is 44.924/48.095 mm. Initial physical hashes and joint states match. '
        'This is a serving/input anomaly requiring explanation, not evidence that the unchanged student lost learning.\n\n'
        'The old runner retains the environment while closing/reloading a separate teacher-conditioning renderer '
        'between models. Process/context lifecycle is a candidate explanation; saved data contain no RGB or feature '
        'vectors, so a black camera or exact cause cannot be asserted. MuJoCo 3.3.7 render() does make its context current; '
        'a missing make_current call is therefore not an established diagnosis.\n\n'
        'Prepare isolated model workers with initial-image and historical-action parity checks, then rerun only '
        'the same registered 240-episode diagnostic under a new identity. Keep all old evidence and thresholds. '
        'No G3/G4 training is admitted and no P1 experiment is rerun.\n', encoding='utf-8')
    return output


if __name__ == '__main__':
    print({'episodes_verified': build()['episodes_verified'], 'new_experiment': False})
