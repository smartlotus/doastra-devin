"""PF-2: paired budget-and-schedule contrast, N6F (4000 updates) against N6D (1000 updates).

The two runs share one evaluation protocol: the same `home` condition, the same reset window
86000-86149, the same batched evaluator, the same demonstration arm and the same optimizer seeds.
That makes a matched per-reset analysis legitimate here, unlike the N6D-versus-N6E side by side.

Final mode is strict on purpose. A cell is only accepted when its gate is PASS, its committed
record count equals the registered count, its environment seeds and record keys are unique, its
condition is uniform, and every registered follow-up cell is analysed. Anything less has to be
requested with --allow-partial, which relabels the output as provisional and routes it away from
the reports package. Reviewing this file the other way round - quiet intersection, one analysed
cell presented as a result - is what the F3 finding was about.

Statistics come from scripts/pf_evidence.py: the matched risk difference carries a Wald interval
from a sample-variance standard error and a conservative Clopper-Pearson endpoint interval, both
named as what they are. Power uses the trinomial matched-pair model, and precision is reported as a
sensitivity table over assumed discordance rates rather than as one threshold inferred from a
marginal. A post-observation precision statement can describe a design; it cannot certify a null.

Usage:  python -B scripts/pf2_paired.py [--package DIR] [--allow-partial]
Read-only over runs/.
"""
from __future__ import annotations

import argparse
import datetime as dt
import math
from pathlib import Path

import numpy as np

import pf_evidence as ev

BASELINE = 'runs/n6d_highpower_b10'
FOLLOWUP = 'runs/n6f_d4000_b10'
DIAGNOSTICS = ('final_dxy', 'final_yaw_error_deg', 'steps', 'coverage')
STATE_FIELDS = ('block_xy', 'block_yaw', 'target_xy', 'target_yaw', 'ee_xy')


class PairedDesignError(ValueError):
    """The pairing the analysis claims is not what the records support."""


# The declared precision target and test size for the sensitivity table. Named constants so the
# report renders them from the metadata the helper returns, and so the misbinding that put an
# observed loss rate into `target_power` cannot come back through one edited call site.
TARGET_POWER = 0.8
ALPHA = 0.05

# What each registered contrast is made of. A launcher pins one of these names, and the analysis
# refuses when the runs, update selectors or seeds on the command line do not match it: a directory
# named schedule_S_minus_D holding a replication would be an evidence label that lies. `arms` and
# `condition` are pinned too, because the four names all mean one arm on one window: a d8 or a
# shifted-condition run of `new4_within_seed_recipe` would land in the same directory as the home
# d24 result it is not.
CONTRAST_RUNS = {
    'schedule_S_minus_D': {'baseline': 'n6d_highpower_b10',
                           'followup': 'n8a_schedule_isolated_b10',
                           'baseline_updates': 1000, 'followup_updates': 1000,
                           'seeds': '4201,4202', 'arms': 'd24', 'condition': 'home'},
    'duration_F_minus_S': {'baseline': 'n8a_schedule_isolated_b10',
                           'followup': 'n6f_d4000_b10',
                           'baseline_updates': 1000, 'followup_updates': 4000,
                           'seeds': '4201,4202', 'arms': 'd24', 'condition': 'home'},
    'combined_reference': {'baseline': 'n6d_highpower_b10',
                           'followup': 'n6f_d4000_b10',
                           'baseline_updates': 1000, 'followup_updates': 4000,
                           'seeds': '4201,4202', 'arms': 'd24', 'condition': 'home'},
    'new4_within_seed_recipe': {'baseline': 'n8b_replicate_1000u_b10',
                                'followup': 'n8b_replicate_4000u_b10',
                                'baseline_updates': 1000, 'followup_updates': 4000,
                                'seeds': '4301,4302,4303,4304', 'arms': 'd24', 'condition': 'home'},
}


def assert_contrast_arguments(name: str, args) -> None:
    """Refuse a pinned contrast analysed with another contrast's cells or selectors."""
    spec = CONTRAST_RUNS[name]
    mismatches = []
    for key, value in (('baseline', Path(args.baseline).name),
                       ('followup', Path(args.followup).name),
                       ('baseline_updates', args.baseline_updates),
                       ('followup_updates', args.followup_updates), ('seeds', args.seeds),
                       ('arms', args.arms), ('condition', args.condition)):
        if value != spec[key]:
            mismatches.append(f'{key}={value} != {spec[key]}')
    if mismatches:
        raise SystemExit(f'PF-2 refuses: {name} was invoked with arguments that belong to a '
                         f'different contrast: {"; ".join(mismatches)}')


def apply_holm(cells: list[dict]) -> int:
    """Holm over the analysed cells, recording the family size on each of them.

    The family is the analysed optimizer seeds of one arm on one window, which is what method_notes
    declares it to be. A cell without matched pairs contributes no test and stays out of the family.
    """
    tested = [c for c in cells if c.get('contrast')]
    adjusted = ev.holm_adjust([c['contrast']['mcnemar_exact_two_sided_p'] for c in tested])
    for cell, value in zip(tested, adjusted):
        cell['contrast']['holm_adjusted_p'] = value
        cell['contrast']['holm_family_size'] = len(tested)
    return len(tested)


RECIPE_FIELDS = ('identity', 'schedule_updates', 'condition', 'eval_seed_base', 'eval_count',
                 'seeds', 'arms', 'paired_with', 'decision_rule')


def recipe_of(config: dict, node: dict) -> dict:
    """What the cell was trained under, as the registered records state it.

    The update count comes from the plan node, not the config: N6D is an evaluation-only run, so its
    config carries no `updates` at all and reading one would report the baseline as an unknown length
    and misclassify every contrast built on it. `schedule_updates` does come from the config, because
    only the training stage registers one.
    """
    return {**{k: config.get(k) for k in RECIPE_FIELDS}, 'updates': node.get('updates')}


def denominator(recipe: dict):
    """The update count the cosine decayed over, coupling included.

    Every stage before N8 trained with `schedule_updates` absent, so the denominator was the update
    count; N8-A is the first cell where reading `updates` alone would describe the wrong curve.
    """
    return recipe.get('schedule_updates') or recipe.get('updates')


def contrast_kind(base: dict, follow: dict) -> str:
    """Name the intervention from the two registered recipes, not from a hard-coded stage pair.

    PF-2 is now pointed at three different contrasts, and the prose that follows has to say which
    one it is describing. Reusing the N6F narrative for an N8-A cell would have asserted a
    budget-plus-schedule intervention in a stage built precisely to separate the two.
    """
    updates_change = base.get('updates') != follow.get('updates')
    schedule_change = denominator(base) != denominator(follow)
    if updates_change and schedule_change:
        return 'budget-coupled'
    if updates_change:
        return 'budget-only'
    if schedule_change:
        return 'schedule-isolation'
    return 'replication'


def find_node(runs: list[dict], run_name: str, arm: str, seed: int, updates: int) -> dict:
    """Locate one registered evaluation cell and its committed records.

    `updates` is a selector, not a label: N8-A's follow-up cell carries the same 1000 updates as the
    N6D baseline it is paired against, so a caller that hard-coded 4000 for the follow-up side could
    only ever find the N6F cell. A run whose plan registers two cells for the same arm, seed and
    update count is refused rather than resolved to whichever the walk reached first -- the same rule
    `indexed` applies to repeated reset seeds.
    """
    wanted = Path(run_name).name
    for entry in runs:
        if entry['run'] != wanted:
            continue
        config, _source = ev.run_config(entry)
        matches = [node for node in ev.run_nodes(entry)[0]
                   if node.get('kind') == 'eval' and node.get('arm') == arm
                   and node.get('seed') == seed
                   and not (updates and str(node.get('updates', '')) not in ('', str(updates)))]
        if not matches:
            continue
        if len(matches) > 1:
            raise PairedDesignError(
                f'{run_name} registers {len(matches)} cells for arm={arm} seed={seed} '
                f'updates={updates}: {[n["id"] for n in matches]}; name the run whose plan holds '
                'exactly one such cell')
        node = matches[0]
        directory = ev.node_dir(entry['path'], node['id'])
        records = [r for r in ev.records_of(directory) if not r.get('_unreadable')]
        return {'run': entry['run'], 'node': node['id'], 'directory': directory,
                'updates': node.get('updates', ''), 'arm': arm, 'seed': seed,
                'role': node.get('role', ''), 'gate': ev.gate_of(directory),
                'records': records, 'config': config, 'planned': config.get('eval_count'),
                'registered_eval_cells': [n['id'] for n in ev.run_nodes(entry)[0]
                                          if n.get('kind') == 'eval'],
                'state': entry['state'], 'role_class': entry['role']}
    raise PairedDesignError(f'no evaluation cell for arm={arm} seed={seed} in {run_name}')


def indexed(records: list[dict], cell: dict, condition: str) -> dict:
    """Index by environment seed, refusing the shapes that would silently drop evidence."""
    if not records:
        raise PairedDesignError(f'{cell["run"]}/{cell["node"]} holds no committed records')
    unreadable = [r for r in records if r.get('_unreadable')]
    if unreadable:
        raise PairedDesignError(f'{cell["run"]}/{cell["node"]} has {len(unreadable)} unreadable records')
    seen: dict[int, dict] = {}
    for record in records:
        seed = record.get('seed')
        if not isinstance(seed, int):
            raise PairedDesignError(f'{cell["run"]}/{cell["node"]} has a record without an integer '
                                    'reset seed; pairing cannot be claimed')
        if seed in seen:
            raise PairedDesignError(f'{cell["run"]}/{cell["node"]} repeats reset seed {seed}; the '
                                    'first row would otherwise win silently')
        if record.get('condition') != condition:
            raise PairedDesignError(f'{cell["run"]}/{cell["node"]} mixes conditions: '
                                     f'{record.get("condition")} beside {condition}')
        seen[seed] = record
    return seen


def require_committed(cell: dict) -> None:
    """Full registered coverage for one cell: gate, count and expected reset set."""
    gate = cell['gate']
    if not gate:
        raise PairedDesignError(f'{cell["run"]}/{cell["node"]} has no gate')
    if gate.get('verdict') != 'PASS':
        raise PairedDesignError(f'{cell["run"]}/{cell["node"]} gate verdict is '
                                f'{gate.get("verdict")}, not PASS')
    expected = gate.get('expected')
    if cell['planned'] is not None and expected != cell['planned']:
        raise PairedDesignError(f'{cell["run"]}/{cell["node"]} gate expected {expected} does not '
                                f'match the registered {cell["planned"]}')
    if gate.get('observed') != expected:
        raise PairedDesignError(f'{cell["run"]}/{cell["node"]} committed {gate.get("observed")} of '
                                f'{expected} registered episodes')
    if len(cell['records']) != expected:
        raise PairedDesignError(f'{cell["run"]}/{cell["node"]} has {len(cell["records"])} record '
                                f'files against an expected {expected}')


def paired_counts(base: dict, follow: dict, condition: str) -> tuple[dict, list[dict], list[tuple]]:
    """Match pairs on the reset seed, dropping only episodes that began inside the predicate."""
    b_index = indexed(base['records'], base, condition)
    f_index = indexed(follow['records'], follow, condition)
    shared = sorted(set(b_index) & set(f_index))
    only_base = sorted(set(b_index) - set(f_index))
    only_follow = sorted(set(f_index) - set(b_index))
    if only_base or only_follow:
        raise PairedDesignError(
            f'{base["node"]} and {follow["node"]} do not cover the same resets: '
            f'{len(only_base)} baseline-only, {len(only_follow)} follow-up-only')
    dropped, pairs = [], []
    for seed in shared:
        rb, rf = b_index[seed], f_index[seed]
        if not (rb.get('valid') and rf.get('valid')):
            dropped.append({'env_seed': seed, 'baseline_valid': bool(rb.get('valid')),
                            'followup_valid': bool(rf.get('valid'))})
            continue
        pairs.append((seed, bool(rb.get('success')), bool(rf.get('success')), rb, rf))
    n = len(pairs)
    gain = sum(1 for _, sb, sf, _, _ in pairs if sf and not sb)
    loss = sum(1 for _, sb, sf, _, _ in pairs if sb and not sf)
    both = sum(1 for _, sb, sf, _, _ in pairs if sb and sf)
    summary = {'resets_shared': len(shared), 'pairs_used': n,
               'pairs_dropped_for_initial_success': dropped,
               'successes_both': both, 'successes_neither': n - both - gain - loss,
               'discordant_baseline_only': loss, 'discordant_followup_only': gain,
               'baseline_successes_among_pairs': loss + both,
               'followup_successes_among_pairs': gain + both}
    slim = [{'env_seed': seed, 'baseline_success': sb, 'followup_success': sf}
            for seed, sb, sf, _, _ in pairs]
    return summary, slim, pairs


def diagnostics(pairs: list[tuple]) -> dict:
    out = {}
    for field in DIAGNOSTICS:
        diffs, base_vals, follow_vals = [], [], []
        for _, _, _, rb, rf in pairs:
            if isinstance(rb.get(field), (int, float)) and isinstance(rf.get(field), (int, float)):
                diffs.append(float(rf[field]) - float(rb[field]))
                base_vals.append(float(rb[field]))
                follow_vals.append(float(rf[field]))
        if not diffs:
            out[field] = {'paired_observations': 0}
            continue
        n = len(diffs)
        mean = sum(diffs) / n
        if n > 1:
            var = sum((d - mean) ** 2 for d in diffs) / (n - 1)
            se = math.sqrt(var / n)
        else:
            se = 0.0
        out[field] = {'paired_observations': n,
                      'baseline_mean': round(sum(base_vals) / n, 6),
                      'followup_mean': round(sum(follow_vals) / n, 6),
                      'mean_difference': round(mean, 6),
                      'standard_error': round(se, 6),
                      'difference_ci_lo': round(mean - ev.Z95 * se, 6),
                      'difference_ci_hi': round(mean + ev.Z95 * se, 6),
                      'method': 'mean of paired differences, normal-approximation interval, '
                                'n-1 sample variance'}
    return out


def audit_initial_states(base: dict, follow: dict, pairs: list[tuple], limit: int) -> dict:
    """Compare the pre-action simulator state recorded in each trace.

    Traces store poses, not velocities or joint derivatives, so agreement here is agreement on the
    recorded state components. It is not proof of a bit-identical MuJoCo state, and the difference
    between those two claims is stated in the output rather than glossed.
    """
    b_index = indexed(base['records'], base, 'home')
    f_index = indexed(follow['records'], follow, 'home')
    checked, identical, failures, skipped = 0, 0, [], []
    for seed, _, _, _, _ in pairs[:limit]:
        arrays = []
        for index, cell in ((b_index, base), (f_index, follow)):
            record = index[seed]
            path = cell['directory'] / 'traces' / Path(str(record['trace'])).name
            if not path.is_file():
                skipped.append({'env_seed': seed, 'cell': cell['node'], 'reason': f'no trace {path.name}'})
                arrays = []
                break
            with np.load(path) as pack:
                arrays.append({name: pack[name][0].copy() for name in STATE_FIELDS if name in pack})
        if len(arrays) != 2:
            continue
        checked += 1
        left, right = arrays
        if set(left) != set(right):
            failures.append({'env_seed': seed, 'reason': 'different recorded state components'})
            continue
        same = all(np.array_equal(left[name], right[name]) for name in left)
        identical += int(same)
        if not same:
            failures.append({'env_seed': seed,
                             'baseline': {k: v.tolist() for k, v in left.items()},
                             'followup': {k: v.tolist() for k, v in right.items()}})
    return {'env_seeds_compared': checked, 'recorded_state_identical': identical,
            'state_components_compared': list(STATE_FIELDS),
            'exceptions': failures, 'missing_traces': skipped,
            'coverage': f'{checked} of {len(pairs)} matched pairs',
            'what_this_proves': ('the pre-action pose of the block, target and end effector is the '
                                 'same in both cells for the compared resets, so the two policies '
                                 'were handed the same task instance'),
            'what_this_does_not_prove': ('the traces store poses only. Velocity-level simulator '
                                         'state is not recorded, so this is agreement on the '
                                         'compared components, not proof of a bit-identical MuJoCo '
                                         'state; and the comparison covers the sampled pairs, not '
                                         'every pair, until it is run with a larger limit')}


def inference_stream_audit(base: dict, follow: dict) -> dict:
    """What is actually known about the policy-side random streams.

    An earlier revision asserted the noise was unmatched. That was inferred from differing record
    keys, which only reflect the checkpoint hash, so it was not evidence either way. What can be
    checked from committed records is the batch grouping and the seeding rule; whether the streams
    therefore coincide has to be replayed, and has not been.
    """
    b_index = indexed(base['records'], base, 'home')
    f_index = indexed(follow['records'], follow, 'home')
    common = sorted(set(b_index) & set(f_index))
    same_key = sum(1 for s in common if b_index[s].get('key') == f_index[s].get('key'))
    batch_sizes = sorted({r.get('batch_size') for r in base['records'] + follow['records']
                          if r.get('batch_size') is not None})
    groups_base = {((s - min(common)) // 10 if common else None) for s in common}
    return {'shared_env_seeds': len(common), 'identical_record_keys': same_key,
            'batch_sizes_seen': batch_sizes,
            'batch_groups_covered': len(groups_base),
            'verified_from_records': ('both cells carry one batch size, and the same reset seeds '
                                      'fall into the same groups of ten in the same order, because '
                                      'evaluation_jobs() walks the seed range in order'),
            'why_keys_differ': ('the record key hashes the checkpoint identity, so a different '
                                'checkpoint always yields a different key. Key difference says '
                                'nothing about the random stream'),
            'seeding_rule': ('scripts/n6c_batched_eval.py seeds random/numpy/torch once per batch '
                             'from min(inference_seed); every slot is fed at every step, so the '
                             't-th denoising draw of a slot is a function of the batch seed, the '
                             'slot index and the call index'),
            'status': 'NOT REPLAY-VERIFIED',
            'honest_statement': ('under that rule the streams coincide across the two cells for as '
                                 'long as the same batch groups run the same number of calls, which '
                                 'differs only where episodes terminate at different steps. Neither '
                                 'full correspondence nor a difference has been demonstrated here; '
                                 'settling it needs a replay of one matched batch group, which is '
                                 'GPU work this package does not perform')}


def analyse(base: dict, follow: dict, condition: str, initial_limit: int) -> dict:
    require_committed(base)
    require_committed(follow)
    counts, slim, pairs = paired_counts(base, follow, condition)
    n = counts['pairs_used']
    gain, loss = counts['discordant_followup_only'], counts['discordant_baseline_only']
    result = {
        'baseline': {**{k: base[k] for k in ('run', 'node', 'arm', 'seed', 'updates')},
                     'recipe': recipe_of(base['config'], base)},
        'followup': {**{k: follow[k] for k in ('run', 'node', 'arm', 'seed', 'updates')},
                     'recipe': recipe_of(follow['config'], follow)},
        'condition': condition,
        'n_baseline_records': len(base['records']), 'n_followup_records': len(follow['records']),
        'baseline_gate': (base['gate'] or {}).get('verdict'),
        'followup_gate': (follow['gate'] or {}).get('verdict'),
        'pairs': counts, 'pair_outcomes': slim, 'marginals': {}, 'contrast': {},
        'diagnostics': diagnostics(pairs),
        'inference_stream': inference_stream_audit(base, follow),
        'initial_state_audit': audit_initial_states(base, follow, pairs, initial_limit),
    }
    for label, node in (('baseline', base), ('followup', follow)):
        usable = [r for r in node['records'] if r.get('valid')]
        hits = sum(1 for r in usable if r.get('success'))
        wilson = ev.wilson(hits, len(usable))
        result['marginals'][label] = {
            'records': len(node['records']), 'valid': len(usable), 'successes': hits,
            'rate': round(wilson[0], 6) if wilson else None,
            'wilson_lo': round(wilson[1], 6) if wilson else None,
            'wilson_hi': round(wilson[2], 6) if wilson else None}
    if n:
        prd = ev.paired_risk_difference(gain, loss, n)
        result['contrast'] = {
            'mcnemar_exact_two_sided_p': ev.mcnemar_p_two_sided(gain, loss),
            'discordant_total': gain + loss,
            'estimate': round(prd['estimate'], 6),
            'standard_error': round(prd['standard_error'], 6),
            'wald_interval': [round(v, 6) for v in prd['wald_interval']],
            'cp_bound_interval': [round(v, 6) for v in prd['cp_bound_interval']],
            'method': prd['method'], 'method_conservative': prd['method_conservative'],
            'variance_convention': prd['variance_convention'],
            'boundary_all_tied': prd['boundary'],
            'precision_sensitivity': ev.discordance_sensitivity(n, target_power=TARGET_POWER,
                                                               alpha=ALPHA)}
    return result


def verdict_text(cell: dict, provisional: bool) -> str:
    contrast = cell['contrast']
    if not contrast:
        return 'no matched valid pairs: nothing is estimable'
    gain = cell['pairs']['discordant_followup_only']
    loss = cell['pairs']['discordant_baseline_only']
    head = (f'{gain} pairs won by the follow-up against {loss} lost, exact McNemar '
            f'p={contrast["mcnemar_exact_two_sided_p"]:.4g}, risk difference '
            f'{contrast["estimate"]:+.4f} with a Wald interval '
            f'[{contrast["wald_interval"][0]:+.4f}, {contrast["wald_interval"][1]:+.4f}] and a '
            f'conservative Clopper-Pearson endpoint interval '
            f'[{contrast["cp_bound_interval"][0]:+.4f}, {contrast["cp_bound_interval"][1]:+.4f}]')
    table = contrast['precision_sensitivity']
    usable = [row for row in table if row['detectable_risk_difference'] is not None]
    if usable:
        spread = ('design precision is assumption dependent: assuming reverse-discordance rates '
                  + ', '.join(f'{row["assumed_loss_rate"]:.3f} gives '
                              f'{row["detectable_risk_difference"]:.3f}' for row in usable))
    else:
        target = table[0]['target_power'] if table else None
        reached = f'{target:.0%}' if target is not None else 'the target'
        spread = (f'no assumed discordance rate reaches {reached} power at n='
                  f'{cell["pairs"]["pairs_used"]}')
    tag = 'PROVISIONAL, cell or scope incomplete' if provisional else 'complete cell and scope'
    return (f'[{tag}] {head}. {spread}. This precision is computed after the outcomes were seen, so '
            'it describes the design and cannot certify a null result.')


KIND_TITLES = {
    'budget-coupled': 'a longer training budget, with the cosine schedule stretched along with it',
    'budget-only': 'a longer training budget at a held learning-rate schedule',
    'schedule-isolation': 'the same number of updates under a stretched cosine schedule',
    'replication': 'the same recipe re-trained, cell against cell',
}

# The paragraphs that must not be reused across kinds. Written per kind because a report that
# describes a different intervention than the one its cells carry is the failure mode this stage has
# already been corrected for once.
KIND_LIMITS = {
    'budget-coupled': [
        '- `updates` sits inside the cosine denominator (`scripts/n6_diffusion.py`, warmup 500): at '
        'step 999 the 1000-update schedule has decayed to a learning-rate multiplier of 0.0000 while '
        'the 4000-update schedule still sits at 0.9507. This is a budget **plus schedule** '
        'intervention, not the same trajectory continued. `configs/n8a_schedule_isolated.json` is the '
        'stage designed to separate the two.',
        '- The eight-demo arm was never trained at the longer budget, so nothing here speaks to it.',
    ],
    'budget-only': [
        '- The two cells differ in update count while the cosine denominator is held, so this is the '
        'gradient-step axis on its own. It says nothing about the shape of the learning-rate curve.',
    ],
    'schedule-isolation': [
        '- The update count, data members, seeds and every other hyper-parameter are the same on '
        'both sides, so the only registered difference is the cosine denominator. A gain here is a '
        'learning-rate-shape effect at fixed budget, and it does not speak to extra gradient steps.',
        '- The checkpoint is re-trained rather than continued, so the two sides differ in the '
        'whole trajectory the optimizer walked, not only in the final learning rate.',
    ],
    'replication': [
        '- Nothing in the recipe differs: this is the same training run repeated under a new '
        'optimizer seed. Its output is a spread across training runs, not a treatment effect, and a '
        'paired difference here measures how much two checkpoints of one recipe can disagree.',
    ],
}


KIND_READS = {
    'budget-coupled':
        '- An improvement licenses: *this longer scheduled recipe improves these checkpoints on these '
        'development resets*. It does not separate extra updates from the changed learning-rate '
        'shape; `configs/n8a_schedule_isolated.json` is the stage designed to separate them.',
    'budget-only':
        '- An improvement licenses: *more gradient steps at an unchanged learning-rate shape improve '
        'these checkpoints on these development resets*. It says nothing about schedule shape.',
    'schedule-isolation':
        '- An improvement licenses: *at the same number of updates, stretching the cosine decay '
        'improves this checkpoint on these development resets*. Read together with the N6F contrast, '
        'it splits that result into its budget and schedule parts; on its own it says nothing about '
        'extra gradient steps.',
    'replication':
        '- A difference here licenses only: *two checkpoints of this recipe disagree by this much*. '
        'It is a variance estimate; the treatment claim stays with the stage that changed something.',
}


def report(cells: list[dict], provisional: bool, unanalysed: list[str], kind: str) -> str:
    first = cells[0]
    base_recipe, follow_recipe = first['baseline']['recipe'], first['followup']['recipe']
    lines = [f"# PF-2: {first['followup']['run'].split('/')[-1]} against "
             f"{first['baseline']['run'].split('/')[-1]} - {KIND_TITLES[kind]}", '']
    stamp = dt.datetime.now().astimezone().isoformat(timespec='seconds')
    lines.append(f'Generated {stamp} by `scripts/pf2_paired.py`. '
                 + ('**Provisional: a cell lacked a PASS gate or a registered cell was omitted; '
                    'nothing below is a final result.**' if provisional else
                    'Every analysed cell carried a registered PASS gate at full count, and every '
                    'registered follow-up cell was analysed.'))
    lines.append('')
    lines.append('Cells analysed: ' + ', '.join(f'{c["followup"]["run"]}/{c["followup"]["node"]}'
                                                 for c in cells) + '.')
    if unanalysed:
        lines.append(f'Not analysed and therefore not covered by any statement here: {", ".join(unanalysed)}.')
    lines.append('')
    lines.append('## What this contrast can carry')
    lines.append('')
    window = (f"{base_recipe.get('eval_seed_base')}-"
              f"{base_recipe.get('eval_seed_base', 0) + base_recipe.get('eval_count', 0) - 1}")
    lines.append(f"- Same `{base_recipe.get('condition')}` condition, same reset window {window}, same "
                 'batched evaluator and the same demonstration arm, so one environment seed is the '
                 'same task instance in both cells. The initial-state audit below checks that from '
                 'the traces instead of assuming it.')
    lines.append('- Within one optimizer seed the two checkpoints differ by the training recipe '
                  'only, which makes this a paired recipe contrast at fixed data.')
    lines.append('')
    lines.append('## What it cannot carry')
    lines.append('')
    for bullet in KIND_LIMITS[kind]:
        lines.append(bullet)
    lines.append('- The policy-side random stream is not established either way. See '
                  '`inference_stream`: the rule is known, the consequence for these two cells was '
                  'not replayed.')
    trained = len(set(follow_recipe.get('seeds') or []))
    lines.append(f'- Each arm is {trained} trained checkpoint{"s" if trained != 1 else ""} per side. '
                  'Pooling the seeds would treat that handful of training runs as if they were '
                  'hundreds of independent models, so no pooled test is reported.')
    lines.append(f"- The {base_recipe.get('eval_count')} resets were already inspected during "
                 'development. This is a development contrast, not untouched prospective '
                 'confirmation.')
    lines.append('')
    lines.append('## Results')
    lines.append('')
    for cell in cells:
        lines.append(f'### arm {cell["baseline"]["arm"]} / optimizer seed {cell["baseline"]["seed"]}')
        lines.append('')
        lines.append('| cell | records | valid | successes | rate | Wilson 95% | gate |')
        lines.append('|---|---:|---:|---:|---:|---|---|')
        for key in ('baseline', 'followup'):
            recipe = cell[key]['recipe']
            label = (f"{key} {recipe['updates']}u"
                     + (f"/cos{denominator(recipe)}"
                        if denominator(recipe) != recipe['updates'] else ''))
            m = cell['marginals'][key]
            lines.append(f'| {label} | {m["records"]} | {m["valid"]} | {m["successes"]} | '
                         f'{m["rate"] if m["rate"] is not None else "-"} | '
                         f'{m["wilson_lo"] if m["wilson_lo"] is not None else "-"} to '
                         f'{m["wilson_hi"] if m["wilson_hi"] is not None else "-"} | '
                         f'{cell[key + "_gate"]} |')
        lines.append('')
        pairs = cell['pairs']
        lines.append(f'- matched valid pairs: **{pairs["pairs_used"]}** shared resets, with '
                     f'{len(pairs["pairs_dropped_for_initial_success"])} dropped because a cell '
                     'started already inside the success predicate')
        lines.append(f'- both succeed {pairs["successes_both"]}, neither {pairs["successes_neither"]}, '
                     f'baseline only {pairs["discordant_baseline_only"]}, follow-up only '
                     f'{pairs["discordant_followup_only"]}')
        audit = cell['initial_state_audit']
        lines.append(f'- recorded initial state compared from the traces: {audit["coverage"]}, '
                     f'{audit["recorded_state_identical"]}/{audit["env_seeds_compared"]} identical '
                     f'({audit["what_this_does_not_prove"]})')
        stream = cell['inference_stream']
        lines.append(f'- inference noise: {stream["status"]}; {stream["honest_statement"]}')
        lines.append(f'- **{verdict_text(cell, provisional)}**')
        holm = cell['contrast'].get('holm_adjusted_p')
        if holm is not None:
            size = cell['contrast'].get('holm_family_size')
            lines.append(f'- Holm over the {size} analysed seed contrast{"s" if size != 1 else ""} of '
                         f'this arm and window: p={holm:g} '
                         f'(raw {cell["contrast"]["mcnemar_exact_two_sided_p"]:g})')
        lines.append('')
        lines.append('  secondary paired diagnostics (follow-up minus baseline):')
        for field, item in cell['diagnostics'].items():
            if item.get('paired_observations'):
                lines.append(f'  - `{field}`: {item["mean_difference"]:+.5f} '
                             f'[{item["difference_ci_lo"]:+.5f}, {item["difference_ci_hi"]:+.5f}] '
                             f'se={item["standard_error"]:.5f}, from {item["baseline_mean"]:.5f} to '
                             f'{item["followup_mean"]:.5f}')
            else:
                lines.append(f'  - `{field}`: no paired values')
        lines.append('')
        rows = cell['contrast'].get('precision_sensitivity')
        if rows:
            meta = rows[0]
            lines.append('  design precision under assumed reverse-discordance rates '
                         f'(target power {meta["target_power"]:g}, alpha {meta["alpha"]:g}, '
                         'exact McNemar):')
            lines.append('')
            lines.append('  | assumed loss rate | detectable gain rate | detectable difference | power '
                         'comes from |')
            lines.append('  |---:|---:|---:|---|')
            for row in cell['contrast']['precision_sensitivity']:
                gain = row['detectable_gain_rate']
                lines.append(f'  | {row["assumed_loss_rate"]:.3f} | '
                             + (f'{gain:.3f} | {row["detectable_risk_difference"]:+.3f} | '
                                f'{row["power_comes_from"]} |'
                                if gain is not None else 'not reachable | - | - |'))
            lines.append('')
            lines.append('  A row whose power comes from the loss side is not a claim that this design '
                         'could detect an improvement of that size: under that assumed loss rate the '
                         'test already reaches the target power on the shortfall before any gain '
                         'exists. These numbers are computed after the outcomes were seen.')
            lines.append('')
    lines.append('## Multiplicity, stated as what it is')
    lines.append('')
    lines.append('- The family is the analysed optimizer seeds of one arm on one window. Any '
                  'correction applied to it is an analysis clarification made during the study '
                  'before N7 outcomes existed, not an external preregistration.')
    lines.append('')
    lines.append('## Interpretation limits written down before reading the sign')
    lines.append('')
    lines.append(KIND_READS[kind])
    lines.append('- No improvement licenses only: *this specific intervention did not demonstrate a '
                  'clear gain at the precision above*. It does not rule out undertraining in '
                  'general, does not establish an architectural ceiling, and does not extend beyond '
                  f"the arm ({first['baseline']['arm']}) and update count "
                  f"({follow_recipe.get('updates')}) this stage registered.")
    lines.append('- A difference inside the interval is a precision limit, not evidence of '
                  'equivalence.')
    rule = follow_recipe.get('decision_rule')
    lines.append(f"- The `decision_rule` registered in `{follow_recipe.get('identity')}` "
                  f"(`{first['followup']['run']}/manifest.json`)"
                  + (' promised that a negative result would rule out the undertraining explanation. '
                     'That branch is withdrawn here on the schedule confound and the two-run, '
                     'single-arm scope. The frozen file and manifest stay untouched on purpose: '
                     'rewriting a registered rule afterwards is not a correction.'
                     if kind == 'budget-coupled' else
                     f' is quoted as registered: "{str(rule)[:400]}"' if rule else ' is absent.'))
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='PF-2 paired N6D/N6F contrast')
    parser.add_argument('--out', default=None, help='override the stage directory (rehearsal)')
    parser.add_argument('--package', default=None, help='final package root')
    parser.add_argument('--baseline', default=BASELINE)
    parser.add_argument('--followup', default=FOLLOWUP)
    parser.add_argument('--baseline-updates', type=int, default=1000,
                        help='the update count that selects the baseline cell; N8-A pairs two '
                             '1000-update checkpoints, so this cannot stay hard-wired to the N6F case')
    parser.add_argument('--followup-updates', type=int, default=4000,
                        help='the update count that selects the follow-up cell')
    parser.add_argument('--arms', default='d24')
    parser.add_argument('--seeds', default='4201,4202')
    parser.add_argument('--condition', default='home')
    parser.add_argument('--initial-audit', type=int, default=12)
    parser.add_argument('--allow-partial', action='store_true',
                        help='rehearsal only: analyse incomplete cells, label them provisional, '
                             'and write to .runtime instead of the reports package')
    parser.add_argument('--contrast', default=None, choices=sorted(CONTRAST_RUNS),
                        help='the registered contrast this analysis is; it selects the output '
                             'directory and must agree with the runs and selectors given here')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)
    if args.contrast:
        assert_contrast_arguments(args.contrast, args)

    runs = ev.load_runs()
    cells, problems = [], []
    for arm in [a for a in args.arms.split(',') if a]:
        for seed in [int(s) for s in args.seeds.split(',') if s]:
            try:
                base = find_node(runs, args.baseline, arm, seed, args.baseline_updates)
                follow = find_node(runs, args.followup, arm, seed, args.followup_updates)
                cells.append(analyse(base, follow, args.condition, args.initial_audit))
            except PairedDesignError as exc:
                if not args.allow_partial:
                    raise SystemExit(f'PF-2 refuses: {exc}\nRe-run after the campaign closes, or '
                                     'pass --allow-partial for a rehearsal.')
                problems.append(str(exc))

    if not cells:
        raise SystemExit('PF-2 produced no analysed cell: ' + '; '.join(problems))
    kinds = {contrast_kind(c['baseline']['recipe'], c['followup']['recipe']) for c in cells}
    if len(kinds) > 1:
        raise SystemExit(f'PF-2 refuses: the analysed cells are not one kind of contrast: {sorted(kinds)}')
    kind = kinds.pop()
    holm_family = apply_holm(cells)
    provisional = bool(problems) or not all(c['followup_gate'] == 'PASS' for c in cells)
    followup_name = Path(args.followup).name
    registered = find_node(runs, args.followup, cells[0]['followup']['arm'],
                           cells[0]['followup']['seed'],
                           args.followup_updates)['registered_eval_cells']
    unanalysed = sorted(set(registered) - {c['followup']['node'] for c in cells})
    provisional = provisional or bool(unanalysed)
    if provisional and not args.allow_partial:
        raise SystemExit('PF-2 would report a provisional scope without --allow-partial: '
                         + '; '.join(problems + [f'unanalysed registered cells: {unanalysed}']))
    if args.contrast:
        # A destination override is for rehearsals. In final mode the registered name owns its
        # registered path, or the path stops identifying the evidence that sits in it.
        if args.out and not provisional:
            raise SystemExit(f'PF-2 refuses: contrast {args.contrast} is final, so it writes to its '
                             f'registered contrast directory, not to --out {args.out!r}. Drop --out, '
                             'or analyse without --contrast.')
        out = ev.contrast_directory(args.contrast, args.out, None if provisional else args.package)
    else:
        out = ev.stage_directory('pf2', args.out, None if provisional else args.package)
    if provisional and not args.out:
        out = ev.ROOT / '.runtime/pf2_partial'
    ev.prepare_out_dir(out, args.overwrite or provisional, stage='pf2')

    flat = []
    for cell in cells:
        contrast = cell['contrast']
        flat.append({'arm': cell['baseline']['arm'], 'optimizer_seed': cell['baseline']['seed'],
                     'baseline_cell': f'{cell["baseline"]["run"]}/{cell["baseline"]["node"]}',
                     'followup_cell': f'{cell["followup"]["run"]}/{cell["followup"]["node"]}',
                     'matched_pairs': cell['pairs']['pairs_used'],
                     'baseline_valid': cell['marginals']['baseline']['valid'],
                     'baseline_successes': cell['marginals']['baseline']['successes'],
                     'baseline_rate': cell['marginals']['baseline']['rate'],
                     'followup_valid': cell['marginals']['followup']['valid'],
                     'followup_successes': cell['marginals']['followup']['successes'],
                     'followup_rate': cell['marginals']['followup']['rate'],
                     'discordant_baseline_only': cell['pairs']['discordant_baseline_only'],
                     'discordant_followup_only': cell['pairs']['discordant_followup_only'],
                     'risk_difference': contrast.get('estimate'),
                     'standard_error': contrast.get('standard_error'),
                     'wald_lo': (contrast.get('wald_interval') or [None, None])[0],
                     'wald_hi': (contrast.get('wald_interval') or [None, None])[1],
                     'cp_bound_lo': (contrast.get('cp_bound_interval') or [None, None])[0],
                     'cp_bound_hi': (contrast.get('cp_bound_interval') or [None, None])[1],
                     'mcnemar_p': contrast.get('mcnemar_exact_two_sided_p'),
                     'holm_adjusted_p': contrast.get('holm_adjusted_p'),
                     'holm_family_size': contrast.get('holm_family_size'),
                     'initial_states_compared': cell['initial_state_audit']['env_seeds_compared'],
                     'initial_states_identical': cell['initial_state_audit']['recorded_state_identical'],
                     'noise_stream': cell['inference_stream']['status'],
                     'scope_complete': 'no' if provisional else 'yes',
                     'provisional': 'yes' if provisional else 'no'})
    ev.write_csv(out / 'paired_budget_contrasts.csv', flat, list(flat[0].keys()))
    ev.write_json(out / 'paired_validity_audit.json', {
        'generated': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'contrast_kind': kind,
        'contrast': args.contrast,
        'target_power': TARGET_POWER, 'alpha': ALPHA, 'holm_family_size': holm_family,
        'baseline_updates': args.baseline_updates, 'followup_updates': args.followup_updates,
        'provisional': provisional, 'refusals': problems,
        'unanalysed_followup_cells': unanalysed,
        'method_notes': {'interval': 'Wald from the n-1 sample-variance standard error of the paired '
                                     'difference, plus a conservative Clopper-Pearson endpoint '
                                     'interval via the union bound; neither is called Miettinen',
                         'precision': 'exact McNemar power under the trinomial matched-pair model, '
                                      'reported as a table over assumed reverse-discordance rates; '
                                      'post-observation, therefore descriptive of precision only',
                         'precision_parameters': f'target_power={TARGET_POWER}, alpha={ALPHA}, '
                                                 'passed by keyword after an earlier call bound an '
                                                 'observed reverse-discordance rate to target_power',
                         'holm': f'Holm step-down over the {holm_family} analysed seed contrast'
                                 f'{"s" if holm_family != 1 else ""} of this arm and window, which '
                                 'is the family this file declares',
                         'family': 'the analysed optimizer seeds of one arm on one window, '
                                   'clarified during the study, not externally preregistered'},
        'cells': cells})
    # The published v3 package names this file after the stage it analysed, and PF-1's index points
    # at that name; a budget-coupled rerun must keep producing it. Any other kind gets its own name
    # rather than an N6F title over an N8 table.
    # A pinned contrast names its narrative after the follow-up run: pf2/new4_within_seed_recipe/
    # cannot host a file called N6F_INTERPRETATION.md. The legacy no-contrast path keeps the old
    # name, because the published budget-coupled rerun must keep producing it.
    if args.contrast:
        narrative = f'{followup_name.upper()}_INTERPRETATION.md'
    else:
        narrative = ('N6F_INTERPRETATION.md' if kind == 'budget-coupled'
                     else f'{followup_name.upper()}_INTERPRETATION.md')
    (out / narrative).write_text(report(cells, provisional, unanalysed, kind), encoding='utf-8')
    if not provisional and not args.out:
        ev.write_index(ev.package_root(args.package))

    if args.contrast:
        print(f'PF-2 contrast {args.contrast}: {ev.PF2_CONTRASTS[args.contrast]}; '
              f'Holm over {holm_family} analysed contrast{"s" if holm_family != 1 else ""}')
    for row in flat:
        print(f'PF-2 arm {row["arm"]} seed {row["optimizer_seed"]}: pairs={row["matched_pairs"]} '
              f'{row["baseline_successes"]}/{row["baseline_valid"]} -> '
              f'{row["followup_successes"]}/{row["followup_valid"]} '
              f'difference={row["risk_difference"]} wald=[{row["wald_lo"]}, {row["wald_hi"]}] '
              f'mcnemar_p={row["mcnemar_p"]} holm_p={row["holm_adjusted_p"]}')
    if provisional:
        print(f'  PROVISIONAL rehearsal written to {out}')
    else:
        print(f'  written to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
