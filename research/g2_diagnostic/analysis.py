"""Audit saved trajectories and describe paired changes without launching models."""
import argparse
import csv
from pathlib import Path
import numpy as np
from research.skill_recovery import common
from research.fte_followup.recovery_validation import paired_effect

ROOT = common.ROOT
SOURCE = ROOT / 'runs/g2_mechanism_20261009'
REPORT = ROOT / 'reports/g2_diagnostic_20261009'


def first_index(mask):
    positions = np.flatnonzero(mask)
    return int(positions[0]) if len(positions) else None


def metrics(row, arrays):
    steps = row['steps']
    if len(arrays['action_xy']) != steps or len(arrays['dxy']) != steps + 1:
        raise ValueError('trajectory/action length disagreement')
    success = (arrays['dxy'][1:] <= .015) & (arrays['yaw_error_deg'][1:] <= 5.)
    if bool(success.any()) != row['success']:
        raise ValueError('trajectory disagrees with success receipt')
    noise = arrays['executed_noise_xy']
    mask = np.repeat(arrays['intervention_applied'], 6)[:steps]
    if noise.shape != (steps, 2) or len(mask) != steps:
        raise ValueError('executed noise length disagreement')
    first_contact = first_index(arrays['ee_block_contact'])
    return {
        'first_logged_contact_step': None if first_contact is None else first_contact + 1,
        'first_near_step': first_index(arrays['dxy'] <= .04),
        'first_angle_closed_step': first_index(arrays['yaw_error_deg'] <= 5),
        'minimum_dxy_mm': float(arrays['dxy'].min() * 1000),
        'final_dxy_mm': float(arrays['dxy'][-1] * 1000),
        'final_yaw_deg': float(arrays['yaw_error_deg'][-1]),
        'block_path_mm': float(np.linalg.norm(np.diff(arrays['block_xy'], axis=0), axis=1).sum() * 1000),
        'executed_noise_energy_mm2': float(np.square(noise).sum() * 1e6),
        'executed_noise_mean_x_mm': float(noise[:, 0].mean() * 1000),
        'executed_noise_mean_y_mm': float(noise[:, 1].mean() * 1000),
        'exposed_steps': int(mask.sum()),
        'exposed_fraction': float(mask.mean()),
        'noise_rms_exposed_mm': float(np.sqrt(np.square(noise[mask]).sum(-1).mean()) * 1000) if mask.any() else 0.,
    }


def load_source(source=SOURCE):
    source = Path(source)
    result = common.read_json(source / 'RESULT.json')
    if result['status'] != 'COMPLETE' or result['total_episodes'] != 680:
        raise ValueError('requires the completed fixed G2 cycle')
    records, files, physical = {}, {}, None
    for seed in (6101, 6102):
        run = source / f'seed_{seed}'
        registered = common.read_json(run / 'RESULT.json')['rows']
        receipts = list((run / 'units/mechanism').glob('*.json'))
        if len(receipts) != 340:
            raise ValueError('incomplete or extra G2 receipts')
        records[seed] = {}
        for name, rows in registered.items():
            if len(rows) != 20:
                raise ValueError('cell size drift')
            records[seed][name] = {}
            for row in rows:
                key = f'{name}|{row["reset_seed"]}'
                saved = common.episode_unit(run, 'mechanism', key)
                if saved is None or saved[0] != row or not row['valid']:
                    raise ValueError('raw receipt/result disagreement')
                records[seed][name][row['reset_seed']] = (row, saved[1], metrics(row, saved[1]))
            hashes = {k: r[0]['initial_state_sha256'] for k, r in records[seed][name].items()}
            if physical is not None and hashes != physical:
                raise ValueError('physical reset pairing mismatch')
            physical = hashes
        for p in [run / 'RESULT.json', run / 'RESETS_MATERIALIZED.json', *receipts]:
            files[str(p.relative_to(ROOT))] = common.sha256_file(p)
        for p in receipts:
            files[str(p.with_suffix('.npz').relative_to(ROOT))] = common.sha256_file(p.with_suffix('.npz'))
    files[str((source / 'RESULT.json').relative_to(ROOT))] = common.sha256_file(source / 'RESULT.json')
    return records, files


def paired_description(base, candidate):
    keys = sorted(base)
    if set(keys) != set(candidate):
        raise ValueError('pairing mismatch')
    wins = [k for k in keys if candidate[k][0]['success'] and not base[k][0]['success']]
    losses = [k for k in keys if base[k][0]['success'] and not candidate[k][0]['success']]
    transitions = {}
    for k in keys:
        transition = base[k][0]['stage'] + ' -> ' + candidate[k][0]['stage']
        transitions[transition] = transitions.get(transition, 0) + 1
    return {'paired': paired_effect([base[k][0] for k in keys], [candidate[k][0] for k in keys]),
            'gained_resets': wins, 'lost_resets': losses, 'stage_transitions': transitions,
            'median_noise_energy_mm2': float(np.median([candidate[k][2]['executed_noise_energy_mm2'] for k in keys])),
            'median_exposed_fraction': float(np.median([candidate[k][2]['exposed_fraction'] for k in keys]))}


def build(source=SOURCE, report=REPORT):
    report = Path(report)
    report.resolve().relative_to(ROOT)
    records, files = load_source(source)
    comparisons, cross_seed, flat = {}, {}, []
    for seed, arms in records.items():
        comparisons[str(seed)] = {name: paired_description(arms['baseline'], values)
                                  for name, values in arms.items() if name != 'baseline'}
        for name, values in arms.items():
            for reset, (row, arrays, derived) in values.items():
                flat.append(dict(train_seed=seed, arm=name, reset_seed=reset, success=row['success'],
                                 stage=row['stage'], steps=row['steps'], **derived))
    for name in records[6101]:
        keys = sorted(records[6101][name])
        equal = mismatched = 0
        for k in keys:
            a, b = records[6101][name][k][1], records[6102][name][k][1]
            # Before trajectories diverge, the first intervention draws can be compared directly.
            equal += int(np.array_equal(a['noise_chunks'][0], b['noise_chunks'][0]))
            mismatched += int(not np.array_equal(a['block_xy'][0], b['block_xy'][0]))
        cross_seed[name] = {'identical_first_noise_blocks': equal, 'pairs': len(keys),
                            'initial_block_xy_mismatches': mismatched}
    # Reset is the statistical cluster; models are two fixed instances, not random training replicates.
    interactions = {}
    for name in comparisons['6101']:
        keys = sorted(records[6101][name])
        values = np.asarray([
            (int(records[6101][name][k][0]['success']) - int(records[6101]['baseline'][k][0]['success'])) -
            (int(records[6102][name][k][0]['success']) - int(records[6102]['baseline'][k][0]['success']))
            for k in keys], dtype=float)
        rng = np.random.default_rng(7312)
        samples = values[rng.integers(len(values), size=(10000, len(values)))].mean(1) * 100
        interactions[name] = {'seed6101_minus_seed6102_effect_pp': float(values.mean() * 100),
                              'reset_cluster_bootstrap_95_pp': np.percentile(samples, [2.5, 97.5]).tolist()}
    from research.p1_closeout.contract import digest
    output = {'status': 'OFFLINE_ANALYSIS_COMPLETE', 'verified_episodes': len(flat),
              'source_manifest_digest': digest(files), 'comparisons_to_baseline': comparisons,
              'cross_seed_checks': cross_seed, 'seed_interactions': interactions, 'causal_explanation_established': False,
              'scope': 'post hoc description of 20 shared development resets; no new rollout or model selection'}
    common.write_json(report / 'SOURCE_MANIFEST.json', files)
    common.write_json(report / 'ANALYSIS.json', output)
    with (report / 'trajectory_metrics.csv').open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    lines = ['# G2 saved-trajectory analysis', '',
             'All 680 committed trajectories were checksum-verified against their receipts and stage results. '
             'The two models share 20 initial physical states. No simulation or teacher query was executed.', '',
             '## Paired intervention effects relative to each model baseline', '',
             '| Intervention | Seed 6101 gain / loss; effect | Seed 6102 gain / loss; effect |',
             '|---|---|---|']
    for name in comparisons['6101']:
        parts = []
        for seed in ('6101', '6102'):
            value = comparisons[seed][name]; p = value['paired']
            parts.append(f"{len(value['gained_resets'])}/{len(value['lost_resets'])}; {p['difference_pp']:+.0f} pp {p['paired_bootstrap_95_percent_interval_pp']}")
        lines.append('| ' + name + ' | ' + ' | '.join(parts) + ' |')
    lines += ['', '## Interpretation and limits', '',
              'For full-episode X noise, seed 6101 gained seven successes and lost none: six gains came from '
              'baseline endgame failures and one from rotation completion. Seed 6102 gained two and lost one; '
              'its baseline had only one endgame failure (versus six at seed 6101). The available opportunities '
              'for endgame rescue therefore differ substantially. These stage labels describe behavior, not causality.', '',
              'Before-first-logged-contact X noise gained nine successes at seed 6101 and two at seed 6102, '
              'with no lost baseline successes. The median exposed fraction was about 0.91 and 1.00 respectively. '
              'The sampled contact signal often does not terminate exposure; this intervention is not reliably '
              'restricted to the physical approach stage. This limits the meaning of an early-contact mechanism claim.', '',
              'The registered X-versus-Y gate is distinct from an intervention-versus-baseline effect. '
              'A positive X-minus-Y contrast does not establish that X noise improves the policy, '
              'that Y is the cause of actual student errors, or that a weighted training objective will help.', '',
              'The models have different baseline success sets and failure trajectories. '
              'Noise changes later observations and actions, exposure duration and termination. '
              'These are closed-loop path changes, not equal whole-episode noise doses. '
              'Only one noise stream per reset/structure was used; chance realization and model-specific response remain confounded.', '',
              'Contact is a sampled T_block--Fixed_Jaw signal. Absence of this signal is not absence of all physical contact. '
              'All secondary intervals are descriptive, without multiple-comparison correction, and cannot replace the missed registered gate.', '',
              '## Next information-bearing diagnostic', '',
              'Prepare an independent, bounded diagnostic on the same explicitly reused development resets: '
              'two unchanged FTE models, two complete repetitions of baseline, and two independent X-noise streams '
              'each with an antithetic sign reversal, applied only before first logged contact. '
              'This separates replay variability, draw/sign dependence and the tentative before-logged-contact signal. '
              'No new training, coordinate selection, threshold changes, confirmation claims or automatic G3/G4 launch.', '']
    (report / 'RESULT_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', default=str(REPORT))
    args = parser.parse_args()
    result = build(report=args.output)
    print({'status': result['status'], 'verified_episodes': result['verified_episodes']})


if __name__ == '__main__':
    main()
