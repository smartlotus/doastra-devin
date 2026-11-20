"""Offline CP5 closure of the executed comparison; never dispatch or change run state."""
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np

from manipulation_lab.storage import ROOT, PROJECT, read_json, file_hash, digest
from manipulation_lab.cubeplace_results import paired_results
from manipulation_lab.cubeplace_behavior import aggregate_run
from manipulation_lab.cubeplace_acceptance import verify_cp1
from manipulation_lab.cubeplace_unit import verify_final_models

OP = ROOT / '.runtime/control/operations/20261009_195000_cubeplace_bcb1274a'
OUT = PROJECT / 'reports/cubeplace_support_20261009/cp5'


def save(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')


def export_case(case, model):
    path = Path(case['trace_path'])
    if file_hash(path) != case['trace_sha256']:
        raise ValueError('Representative trace changed')
    name = f"{model}_episode{case['index']:03d}.csv"
    with np.load(path, allow_pickle=False) as blob, (OUT / 'trajectories' / name).open('w', newline='', encoding='utf-8') as output:
        n = len(blob['action'])
        target = np.vstack([np.zeros(3), np.cumsum(blob['action'][:, :3], axis=0)]) * .008 + [.22, -.04, .09]
        writer = csv.writer(output)
        writer.writerow(['time_s', 'dx', 'dy', 'dz', 'gripper', *[f'joint_{i}' for i in range(6)],
                         *[f'{part}_{axis}' for part in ('object', 'goal', 'ee', 'control_target') for axis in ('x', 'y', 'z')],
                         'double_contact', 'table_contact', 'jaw_open', 'linear_speed', 'angular_speed', 'goal_distance_mm'])
        for t in range(n + 1):
            action = blob['action'][t].tolist() if t < n else [''] * 4
            distance = np.linalg.norm(blob['object_pose'][t, :2] - blob['goal_pose'][t, :2]) * 1000
            writer.writerow([float(blob['time'][t]), *action, *blob['observation.state'][t].tolist(),
                             *blob['object_pose'][t, :3], *blob['goal_pose'][t, :3], *blob['ee_pose'][t, :3], *target[t],
                             bool(blob['fixed_contact'][t] and blob['moving_contact'][t]), bool(blob['table_contact'][t]),
                             bool(blob['jaw_open'][t]), float(blob['linear_speed'][t]), float(blob['angular_speed'][t]), float(distance)])
    return {**case, 'model': model, 'export': 'trajectories/' + name,
            'export_sha256': file_hash(OUT / 'trajectories' / name)}


def figure(behavior):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fields = ('recorded_double_contact', 'effective_lift', 'near_goal_after_lift', 'released_after_lift', 'complete_success')
    labels = ('Double\ncontact', 'Effective\nlift', 'Near\ngoal', 'Release\nafter lift', 'Full\nsuccess')
    order = ('A_886101', 'B_886101', 'A_886102', 'B_886102')
    fig, axes = plt.subplots(1, 4, figsize=(12, 3.6), sharey=True)
    for ax, model in zip(axes, order):
        counts = [behavior[model]['stage_counts'][k] for k in fields]
        ax.bar(range(5), [c * 5 for c in counts], color='#55616b' if model.startswith('A') else '#246482', width=.7)
        for i, c in enumerate(counts):
            ax.text(i, c * 5 + 2, f'{c}/20', ha='center', fontsize=8)
        arm, seed = model.split('_')
        ax.set_title(f"{arm}: {'zero channels' if arm == 'A' else 'control memory'}\nOptimizer seed {seed}", fontsize=10)
        ax.set_xticks(range(5), labels, fontsize=8)
        ax.set_ylim(0, 114)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.spines[['top', 'right']].set_visible(False)
    axes[0].set_ylabel('Episodes reaching recorded state (%)')
    fig.tight_layout()
    fig.savefig(OUT / 'BEHAVIOR_STAGES.png', dpi=180, bbox_inches='tight')
    fig.savefig(OUT / 'BEHAVIOR_STAGES.pdf', bbox_inches='tight')
    plt.close(fig)


def main():
    state = read_json(OP / 'state.json')
    if state['status'] != 'COMPLETE':
        raise ValueError('Development operation must be complete before CP5 closure')
    request = read_json(OP / 'request.json')
    units = request['plan']['units']
    mapping = {(u['seed'], u['arm']): u['run'] for u in units if u['kind'] == 'evaluation'}
    expert = next(u['run'] for u in units if u['kind'] == 'expert')
    result = paired_results(mapping, 'configs/cubeplace_memory_20261009/INITIAL_STATES.json', expert=expert)
    if result != read_json(OP / 'CP3_RESULT.json'):
        raise ValueError('Recomputed result differs from executed result')
    if result['budget_gate']['eligible_for_conditional_budget']:
        raise ValueError('This closure is specifically the registered screen-not-met branch')
    verify_cp1(ROOT / 'runs/cubeplace_memory_20261009/cp1', ROOT / 'configs/cubeplace_memory_20261009/INITIAL_STATES.json')
    models = verify_final_models()
    if any((ROOT / f'runs/evaluation/cubeplace_memory_20261009_CP4_{arm}_{seed}').exists()
           for seed in (886101, 886102) for arm in ('A', 'B')) or (ROOT / 'runs/expert/cubeplace_memory_20261009_CP4_expert').exists():
        raise ValueError('Unexpected confirmation output; do not label CP4 unexecuted')
    before = {str(OP / p): file_hash(OP / p) for p in ('request.json', 'state.json', 'CP3_RESULT.json', 'cubeplace_budget.json')}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'trajectories').mkdir(exist_ok=True)
    behavior, summaries = {}, {}
    for (seed, arm), run in mapping.items():
        key = f'{arm}_{seed}'
        data = aggregate_run(run)
        behavior[key] = data
        if data['stage_counts']['complete_success'] != result['counts'][key]['successes']:
            raise ValueError('Recomputed trajectory success differs from comparison')
        releases = [d for row in data['episodes'] if not row['complete_success'] for d in row['release_distances_mm']]
        summaries[key] = {'stage_counts': data['stage_counts'], 'termination_counts': dict(Counter(r['termination'] for r in data['episodes'])),
                          'failed_release_events': len(releases), 'failed_release_distances_mm': releases,
                          'failed_release_range_mm': [min(releases), max(releases)] if releases else None}
    selections = read_json(OP / 'results/REPRESENTATIVE_CASES.json')
    cases = [export_case(c, model) for model, members in selections['cases'].items() for c in members]
    # Deterministic near-placement example, solely for explanation and never checkpoint selection.
    near = next(r for r in behavior['B_886102']['episodes'] if not r['complete_success']
                and any(18 < d <= 22 for d in r['release_distances_mm']))
    cases.append(export_case({k: near[k] for k in ('index', 'seed', 'trace_path', 'trace_sha256')} |
                             {'category': 'near_placement_failure'}, 'B_886102'))
    save('RESULTS.json', result)
    save('BEHAVIOR_ANALYSIS.json', {'summaries': summaries, 'episodes': behavior,
                                   'scope': 'recorded control-step contact and release events; observational diagnostics, not causal root-cause proof'})
    save('REPRESENTATIVE_TRAJECTORIES.json', {'selection_rule': selections['selection'] + '; plus first B_886102 unsuccessful episode in stable order with a recorded release distance in (18,22] mm, for explanation only', 'cases': cases,
                                             'not_random_population_sample': True,
                                             'near_success_reference': 'B_886102 episode002: first stored lifted-incomplete representative, release distance 21.62 mm; exceeds unchanged 18 mm tolerance'})
    figure(behavior)
    table = ['# CubePlace evidence table', '',
             '| Evidence block | Input/role | Complete successes / eligible episodes | Interpretation |',
             '|---|---|---|---|',
             '| Historical S2, random/pretrained init | Goal position; four disjoint 50-reset windows | 0/200 (each model 0/50) | Valid historical negative; not paired to this cycle |',
             '| Historical RC1, BC | Different data/sampling/recipe; main spatial matrix | 34/493; home 5/100, shifted 29/393 | Historical success; seven missing outcomes excluded |',
             '| Historical RC1, uniform consistency | Same historical matrix, confounded recipe comparison | 0/500 | No isolated consistency causal conclusion |',
             '| Historical RC1, validity weighted | Same historical matrix, different coefficient | 0/500 | No isolated weighting causal conclusion |']
    for key, c in sorted(result['counts'].items()):
        lo, hi = c['wilson_interval_pp']
        table.append(f"| Current {key} | Capacity-matched {'zero' if key.startswith('A') else 'control-memory'} channels; same 20 home resets | {c['successes']}/{c['eligible']} | 95% Wilson {lo:.2f}–{hi:.2f}% |")
    table += ['| Current expert | Same 20 physical home resets | 20/20 | Reference reachability; no student episodes excluded |', '',
              'Historical blocks are not pooled with the new comparison. RC1 BC training/run identities are indexed in ../CP0_EVIDENCE.json; original correction remains ../../research_audit_20261001/rev_001/RC1_CORRECTION.md.',
              'Current difference: optimizer seed 886101 = 0 pp; 886102 = +15 pp (four B-only successes, one A-only success). Equal-seed mean = +7.5 pp; initial-state group bootstrap interval = [-2.5, +17.5] pp.']
    (OUT / 'RESULT_TABLE.md').write_text('\n'.join(table) + '\n', encoding='utf-8')
    manuscript = '''# Supplementary task: CubePlace control-memory diagnostic

## Task and controlled comparison

CubePlace is a simulated SO100 pick-and-place task. Full success requires a recorded effective lift, placement within an unchanged 18 mm planar tolerance, table support, release, end-effector retreat of at least 45 mm, and stable motion for 0.5 s. The action contains normalized translation increments and gripper control at 10 Hz; the maximum translation is 8 mm per control step. Partial lifting is not counted as full success.

We compared two capacity-matched ACT policies with identical 11-dimensional low-dimensional inputs and two 128-by-128 RGB cameras. Both received six joint coordinates and two initial goal coordinates read from simulator geometry. Thus, this is a goal-conditioned policy experiment, not a pure-vision deployment claim. Arm A appended three zeros after normalization. Arm B appended the accumulated control-target displacement divided by a fixed 0.1 m scale, reconstructed from actions executed strictly before the current observation. No expert phase, future action, or moving-object ground truth entered the policy. Both arms used the original 30-episode S2 training partition and nine validation episodes; the nine reserved test episodes were not opened. Four policies used optimizer seeds 886101 and 886102, matched initialization and sampling schedules, and fixed final checkpoints at 10,000 updates. Full recipe, source and input identities are bound by the original run manifests.

The same 20 newly registered home initial states were evaluated for each student and the scripted expert. Expert replay/material checks passed for four original training cases before training. The development comparison contains 80 eligible student episodes and 20 expert episodes. A disk-full interruption occurred during evaluation; recovery preserved submitted results and completed the remaining cells without retraining or changing the schedule. There are no missing outcomes in the final comparison. A terminal command-line status error occurred after the completed outputs were saved; it did not alter the outcome records.

## Complete-task results and the registered decision

For seed 886101, A and B each achieved 0/20 successes. For seed 886102, A achieved 2/20 and B achieved 5/20. On matched initial states, the latter seed had four B-only successes and one A-only success, a difference of +15 percentage points. The equal-weight mean over the two fixed optimizer seeds was +7.5 percentage points. A 10,000-resample initial-state group bootstrap, retaining all four outcomes within each resampled state, gave a 95% percentile interval of [-2.5, +17.5] percentage points. This describes initial-state uncertainty for these four fixed models, not uncertainty over the population of optimizer seeds. Per-model Wilson intervals and separate historical evidence blocks are reported in [RESULT_TABLE.md](RESULT_TABLE.md). The expert succeeded on all 20 states.

The preregistered expenditure screen required at least 5/20 successes for B at each optimizer seed and an equal-seed gain of at least 10 percentage points, together with verifiable pairing and expert success of at least 16/20. The expert and integrity conditions passed; both student-effect conditions failed. CP4 was therefore not entered. Its 40 reserved confirmation states were not evaluated, no additional seed or training was added, and the success tolerance and checkpoint choice were unchanged. The maximum plan allowance of 308 episodes was conditional, not a requirement to exhaust the allowance.

## Observed failure structure

![Behavior states reached by the fixed student models](BEHAVIOR_STAGES.png)

**Figure.** Counts over 20 eligible episodes per model. The columns report states observed at recorded control steps rather than a continuous-contact proof or a necessarily monotone funnel. Near-goal means planar proximity after an effective lift; release means observed open jaw without either finger contact after a lift. Full success is independently reconstructed with the unchanged task tracker. The source episode metrics are in [BEHAVIOR_ANALYSIS.json](BEHAVIOR_ANALYSIS.json).

The two optimizer seeds exhibited distinct failure patterns. At seed 886101, A recorded no double-finger contact or effective lift; B recorded double contact in 2/20 episodes and an effective lift in 1/20, with no full successes. These trajectories locate the dominant observed failure before stable task acquisition. They do not distinguish perception, approach geometry, optimization or temporal-supervision errors as its cause.

At seed 886102, A recorded effective lifts in 11/20 episodes, release after lifting in 2/20, and full success in 2/20. B recorded double contact, effective lift and release after lifting in all 20 episodes, but reached the target neighborhood and full success in only 5/20. Across B's 15 failed episodes at this seed, the recorded release-state planar distance was 19.88–34.15 mm, outside the unchanged 18 mm tolerance. This supports an observed placement-alignment bottleneck after successful lifting. It does not prove that release timing, target-state tracking or perception alone caused that bottleneck. Arm B also lost one initial state that A solved; it did not uniformly dominate A.

Nine deterministic representatives are indexed in [REPRESENTATIVE_TRAJECTORIES.json](REPRESENTATIVE_TRAJECTORIES.json), with low-dimensional CSV exports, original trace paths and checksums. Eight follow the first committed episode of each observed success/lifted-incomplete/no-lift category in stable index order. The ninth is the first unsuccessful B episode at seed 886102 with a recorded release distance in (18,22] mm, chosen solely as a near-placement illustration: episode 002, released at approximately 21.62 mm. These are not a random population sample. The examples illustrate the complete cohort accounting and are not used to select a checkpoint or redefine success.

## Mechanism conclusion and cycle closure

The control-memory intervention accompanied broader recorded behavior acquisition in one optimizer seed, but did not reliably recover full-task performance across both seeds or meet the registered expansion threshold. The evidence therefore weakens the claim that supplying accumulated target memory is sufficient to solve the observed learning failure under this recipe. It leaves the magnitude and reproducibility of its additional complete-task benefit unresolved. An interval crossing zero is not evidence of equivalence, and failure of an expenditure screen is not a permanent rejection of all control-memory methods.

This cycle is closed at CP5 with a controlled, seed-dependent result and observable failure boundaries. No additional experimental budget is assigned to this version. An independently specified future cycle would need a distinguishable mechanism prediction and new authorization; it is not part of this closure. Existing traces can support further offline diagnosis, but neither more seeds nor a relaxed tolerance is an automatic remedy. The finding is supplementary task evidence, not independent confirmation of generalization, a novel algorithm, or cross-task teacher-feature reuse. Historical S2 and RC1 outcomes remain separate and are not pooled into these denominators.

## Reproduction and retained evidence

Run `extensions/manipulation_lab/.venv-train/Scripts/python.exe extensions/manipulation_lab/scripts/close_cubeplace_cp5.py` from the project root with PYTHONPATH set to `extensions/manipulation_lab/src` and PYTHONDONTWRITEBYTECODE=1. This is offline analysis only. The exact operation is `.runtime/control/operations/20261009_195000_cubeplace_bcb1274a` under manipulation_lab; its request, original source archives, final checkpoints and trajectories retain their historical identities. See [CLOSURE.json](CLOSURE.json) for provenance and the plan audit. Code and small-analysis backup do not constitute a backup of the full checkpoints or RGB trajectories.
'''
    (OUT / 'SUPPLEMENTARY_RESULTS_EN.md').write_text(manuscript, encoding='utf-8')
    after = {path: file_hash(path) for path in before}
    if before != after:
        raise ValueError('Original operation state/evidence changed during closure')
    evidence = {p.relative_to(PROJECT).as_posix(): file_hash(p) for p in OUT.rglob('*') if p.is_file() and p.name != 'CLOSURE.json'}
    save('CLOSURE.json', {'schema': 'cubeplace-cp5-closure-v1', 'status': 'CLOSED_REGISTERED_DEVELOPMENT_SCREEN_NOT_MET',
                         'cp4': 'NOT_ENTERED', 'additional_budget_for_this_version': 'CLOSED_BY_USER_INSTRUCTION',
                         'authorization': 'User requested CP5 closeout, no CP4, no added seeds, no tolerance changes, no retraining.',
                         'models': models, 'result_sha256': file_hash(OP / 'CP3_RESULT.json'), 'operation': str(OP),
                         'original_operation_evidence_unchanged': before == after,
                         'complete_student_episodes': 80, 'expert_reference_episodes': 20, 'CP1_material_episodes': 8,
                         'new_training_updates': 0, 'new_simulation_episodes': 0,
                         'active_coordinator_seconds': read_json(OP / 'cubeplace_budget.json')['session_seconds'],
                         'audit': {'CP0_O0_O1': 'COMPLETE', 'CP1': 'COMPLETE', 'CP2': 'COMPLETE',
                                   'CP3': 'COMPLETE_SCREEN_NOT_MET', 'CP4': 'NOT_ENTERED_PER_PLAN', 'CP5': 'COMPLETE',
                                   'management': 'navigation and bounded dry-run complete; no physical migration authorized or executed'},
                         'artifacts': evidence, 'analysis_source_sha256': file_hash(__file__)})
    print(json.dumps({'closure': str(OUT / 'CLOSURE.json'), 'representative_exports': len(cases),
                      'model_summaries': summaries, 'original_operation_unchanged': True}, indent=2))


if __name__ == '__main__':
    main()
