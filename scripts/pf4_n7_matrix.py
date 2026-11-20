"""PF-4 / T5: the N7 matched-reset comparison, with the design frozen before the outcomes.

N7 measures four ACT checkpoints on the reset window 86000-86149 that N6D and N6F already used.
That makes one comparison paired that was never paired before: ACT against Diffusion on the same
task instances. It also creates the temptation to decide the pairing after seeing which pairing
looks best, so this tool splits the work in two and records the split.

  --freeze    writes the contrast matrix. It refuses if any N7 outcome record already exists, and
              it stores that check in the file, so "designed before inspection" is a claim a reader
              can verify rather than a sentence in a docstring.
  --analyze   refuses unless the frozen matrix is present and hashes to itself, and unless every
              declared comparison resolves to a cell whose gate is PASS at its full registered count
              with every record committed; a partial set needs --allow-partial and then goes to
              .runtime labelled provisional.
              Matching is by the initial simulator
              state read from the traces, never by optimizer-seed equality: ACT runs seeds
              3101/3102 and Diffusion runs 4201/4202, and those numbers share nothing.

Frozen design: for each dose (8 and 24 demonstrations) every ACT checkpoint is compared against
every 1000-update Diffusion checkpoint, four pairs per dose, eight in the family, Holm across all
eight. For dose 24 only, every ACT checkpoint is also compared against every 4000-update Diffusion
checkpoint, four more pairs, Holm across those four separately and labelled budget-mismatched. The
N6E cells on window 87000-87149 stay a separate measurement and are used only as a sensitivity
check, never pooled with these.

Usage:  python -B scripts/pf4_n7_matrix.py --freeze [--package DIR]
        python -B scripts/pf4_n7_matrix.py --analyze [--package DIR] [--trace-limit N]
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np

import pf_evidence as ev

STATE_FIELDS = ('block_xy', 'block_yaw', 'target_xy', 'target_yaw', 'ee_xy')
N7_RUN = 'runs/n7_act_paired'
BASE_1000 = 'runs/n6d_highpower_b10'
BASE_4000 = 'runs/n6f_d4000_b10'
ACT_SEEDS = (3101, 3102)
DP_SEEDS = (4201, 4202)
DOSES = (8, 24)
HOLM_FAMILIES = {'same_update': 8, 'budget_mismatched': 4}
MATRIX_NAME = 'N7_CONTRAST_MATRIX.json'

# N8-B: four new optimizer seeds trained at each of the two lengths. Its cells never share an
# optimizer seed with the committed N6D/N6F cells, so PF-2's seed-aligned pairing cannot reach them
# and only initial-state matching can. Two families of eight, Holm within each.
N8B_1000 = 'runs/n8b_replicate_1000u_b10'
N8B_4000 = 'runs/n8b_replicate_4000u_b10'
N8B_SEEDS = (4301, 4302, 4303, 4304)
N8B_HOLM_FAMILIES = {'new_1000_vs_n6d_1000': 8, 'new_4000_vs_n6f_4000': 8}


def n8b_design() -> list[dict]:
    """Sixteen cross-seed comparisons, all on the d24 arm and the 86000-86149 window.

    Deliberately absent: the within-seed 1000-versus-4000 difference of the new runs. That is the
    contrast `configs/n8b_replicate_*.json` pre-declared for PF-2, and repeating it here would let
    the same eight cells be quoted twice under two different multiplicity corrections.
    """
    rows = []
    for new_seed in N8B_SEEDS:
        for base_seed in DP_SEEDS:
            rows.append({'family': 'new_1000_vs_n6d_1000', 'dose_demos': 24, 'arm': 'd24',
                         'replicate_cell': f'{N8B_1000}/eval_i_d24_{new_seed}_r1000',
                         'replicate_optimizer_seed': new_seed, 'replicate_updates': 1000,
                         'committed_cell': f'{BASE_1000}/eval_b_d24_{base_seed}_final',
                         'committed_optimizer_seed': base_seed, 'committed_updates': 1000,
                         'holm_family_size': N8B_HOLM_FAMILIES['new_1000_vs_n6d_1000'],
                         'budget_match': 'equal 1000-update training, different optimizer seed'})
            rows.append({'family': 'new_4000_vs_n6f_4000', 'dose_demos': 24, 'arm': 'd24',
                         'replicate_cell': f'{N8B_4000}/eval_i_d24_{new_seed}_r4000',
                         'replicate_optimizer_seed': new_seed, 'replicate_updates': 4000,
                         'committed_cell': f'{BASE_4000}/eval_f_d24_{base_seed}_u4000',
                         'committed_optimizer_seed': base_seed, 'committed_updates': 4000,
                         'holm_family_size': N8B_HOLM_FAMILIES['new_4000_vs_n6f_4000'],
                         'budget_match': 'equal 4000-update training and schedule, different '
                                         'optimizer seed'})
    return rows


def n8b_outcome_evidence() -> dict:
    """Any N8-B episode record at freeze time. Both runs are inspected together: a design frozen
    after one of the two sides has been read is still a post-hoc design."""
    out = {}
    for name, run in (('replicate_1000u', N8B_1000), ('replicate_4000u', N8B_4000)):
        path = ev.ROOT / Path(run)
        cells = sorted(p.name for p in path.iterdir() if p.is_dir()) if path.is_dir() else []
        out[f'{name}_run_directory_exists'] = path.is_dir()
        out[f'{name}_node_directories'] = cells
        out[f'{name}_episode_records_present'] = sum(
            len(list((path / cell / 'episodes').glob('*.json')))
            for cell in cells if (path / cell / 'episodes').is_dir())
    out['records_present'] = (out['replicate_1000u_episode_records_present']
                              + out['replicate_4000u_episode_records_present'])
    return out


def cell_lookup(runs: list[dict], run_name: str, arm: str, seed: int, updates: int):
    wanted = Path(run_name).name
    for entry in runs:
        if entry['run'] != wanted:
            continue
        for node in ev.run_nodes(entry)[0]:
            if (node.get('kind') == 'eval' and node.get('arm') == arm and node.get('seed') == seed
                    and str(node.get('updates', '')) in ('', str(updates))):
                directory = ev.node_dir(entry['path'], node['id'])
                records = [r for r in ev.records_of(directory) if not r.get('_unreadable')]
                return {'run': wanted, 'node': node['id'], 'directory': directory, 'arm': arm,
                        'optimizer_seed': seed, 'updates': updates, 'gate': ev.gate_of(directory),
                        'records': records, 'state': entry['state'], 'role': entry['role']}
    return None


def design() -> list[dict]:
    """The twelve comparisons, decided without looking at a single N7 outcome."""
    rows = []
    for dose in DOSES:
        arm = f'd{dose}'
        for act_seed in ACT_SEEDS:
            for dp_seed in DP_SEEDS:
                rows.append({'family': 'same_update', 'dose_demos': dose, 'arm': arm,
                             'act_cell': f'{N7_RUN}/eval_g_{arm}_{act_seed}_final',
                             'act_optimizer_seed': act_seed, 'act_updates': 1000,
                             'diffusion_cell': f'{BASE_1000}/eval_b_{arm}_{dp_seed}_final',
                             'diffusion_optimizer_seed': dp_seed, 'diffusion_updates': 1000,
                             'holm_family_size': HOLM_FAMILIES['same_update'],
                             'budget_match': 'equal 1000-update training'})
        if dose == 24:
            for act_seed in ACT_SEEDS:
                for dp_seed in DP_SEEDS:
                    rows.append({'family': 'budget_mismatched', 'dose_demos': dose, 'arm': arm,
                                 'act_cell': f'{N7_RUN}/eval_g_{arm}_{act_seed}_final',
                                 'act_optimizer_seed': act_seed, 'act_updates': 1000,
                                 'diffusion_cell': f'{BASE_4000}/eval_f_{arm}_{dp_seed}_u4000',
                                 'diffusion_optimizer_seed': dp_seed, 'diffusion_updates': 4000,
                                 'holm_family_size': HOLM_FAMILIES['budget_mismatched'],
                                 'budget_match': 'MISMATCHED: 1000 against 4000 updates and a '
                                                 'different cosine denominator'})
    return rows


def n7_outcome_evidence() -> dict:
    """Was there anything to inspect at freeze time? Recorded so a reader can check the claim."""
    run = ev.ROOT / Path(N7_RUN)
    cells = sorted(p.name for p in run.iterdir() if p.is_dir()) if run.is_dir() else []
    records = sum(len(list((run / cell / 'episodes').glob('*.json')))
                  for cell in cells if (run / cell / 'episodes').is_dir())
    return {'n7_run_directory_exists': run.is_dir(), 'n7_node_directories': cells,
            'n7_episode_records_present': records}


# One entry per frozen design. `sides` names the two cell roles and, with it, the column names in
# the published CSV, so the N7 output stays byte-identical while a second family can be added.
# `design` and `evidence` are deferred through a lambda on purpose: a direct reference binds the
# function object at import, and the tests that state their own clean world patch the module name.
FAMILIES = {
    'n7': {
        'matrix': MATRIX_NAME, 'schema': 'n7-contrast-matrix-v1',
        'sides': ('act', 'diffusion'), 'title': 'N7 matched-reset comparisons', 'prefix': 'N7',
        'holm': HOLM_FAMILIES, 'design': lambda: design(),
        'evidence': lambda: n7_outcome_evidence(),
        'evidence_records_key': 'n7_episode_records_present',
        'guard_runs': [N7_RUN],
        'pairing_rule': ('pairs are matched on the initial simulator state read from the traces '
                         '(block pose, target pose, end-effector pose), not on the optimizer seed. '
                         'ACT uses 3101/3102 and Diffusion uses 4201/4202; those identifiers do not '
                         'denote a common initialisation and must never be aligned'),
        'status': 'FROZEN before any N7 outcome was written',
        'columns': {'left': 'ACT cell', 'right': 'Diffusion cell', 'discordant_left': 'A only',
                    'discordant_right': 'D only'},
        'closing': ('Every declared comparison appears above, including any that favour Diffusion. '
                    'Selecting the best ACT against the worst Diffusion is not available as an '
                    'option.'),
        'sensitivity_only': {'run': 'runs/n6e_highpower_b11', 'window': '87000-87149',
                             'rule': 'never pooled with the 86000 cells; reported as a separate '
                                     'measurement of the same checkpoints'},
        'held_elsewhere': [],
        'shared_by': [BASE_1000, BASE_4000, N7_RUN],
        'provenance': ('specified during the study, before N7 outcomes existed, and after the '
                       'N6D/N6F results had been seen. It is not an external preregistration and is '
                       'not described as one'),
        'limitations': [
            'A paired difference on matched resets is a difference between two specific trained '
            'checkpoints on the same task instances. It does not isolate architecture from '
            'normalisation, observation history, action horizon or training recipe.',
            'Two ACT runs and two Diffusion runs are not independent architecture replicates.',
            'The 86000 window is development data that N6D and N6F already inspected.',
            'Traces store poses only, so matched initial states are matched on the recorded '
            'components, not proved bit-identical at velocity level.',
            'Policy inference noise correspondence between the batched Diffusion path and the '
            'serial ACT path is not established; the two evaluators differ in implementation.'],
    },
    'n8b': {
        'matrix': 'N8B_CONTRAST_MATRIX.json', 'schema': 'n8b-contrast-matrix-v1',
        'sides': ('replicate', 'committed'), 'prefix': 'N8B',
        'title': 'N8-B replication across matched resets',
        'holm': N8B_HOLM_FAMILIES, 'design': lambda: n8b_design(),
        'evidence': lambda: n8b_outcome_evidence(),
        'evidence_records_key': 'records_present',
        'guard_runs': [N8B_1000, N8B_4000],
        'pairing_rule': ('pairs are matched on the initial simulator state read from the traces, '
                         'never on the optimizer seed: every comparison here crosses 4301-4304 '
                         'against 4201-4202, and those numbers identify independent training runs. '
                         'The within-seed 1000-versus-4000 difference of the same four new runs is '
                         'the PF-2 contrast this matrix deliberately does not repeat'),
        'status': 'FROZEN before any N8-B outcome was written',
        'columns': {'left': 'new-run cell', 'right': 'committed cell',
                    'discordant_left': 'new only', 'discordant_right': 'committed only'},
        'closing': ('Every declared comparison appears above, including any where a new run lands '
                    'below the committed one. Choosing the flattering direction after the fact is '
                    'not available as an option.'),
        'sensitivity_only': {'run': 'runs/n8a_schedule_isolated_b10', 'window': '86000-86149',
                             'rule': 'N8-A shares this window but re-trains the N6D seeds, so it is '
                                     'paired seed against seed in PF-2 and is not pooled here'},
        'held_elsewhere': [
            'The within-seed budget difference of the four new optimizer seeds belongs to PF-2 with '
            'the discordant counts and exact McNemar test its config pre-declares. Nothing in this '
            'matrix re-tests it.'],
        'shared_by': [BASE_1000, BASE_4000, N8B_1000, N8B_4000],
        'provenance': ('specified before N8 was launched, after the N6D, N6F and N7 results had been '
                       'seen. It is an intra-study design decision, not an external preregistration'),
        'limitations': [
            'A cross-seed difference on matched resets compares two specific training runs of the '
            'same recipe family. It measures how far independent runs of a recipe land apart on the '
            'same task instances; it is not a recipe effect, and the recipe is identical on both '
            'sides of every comparison in the same_update-shaped family.',
            'Four new optimizer seeds per length is still a small population. These comparisons '
            'widen the denominator of a variance statement; they do not turn n=2 into n=large.',
            'The 86000 window is development data that N6D, N6F and N7 already inspected.',
            'Traces store poses only, so matched initial states are matched on the recorded '
            'components, not proved bit-identical at velocity level.',
            'All sixteen comparisons run through the same batched evaluator on both sides, so the '
            'implementation difference that limits the N7 matrix does not apply here; the inference '
            'random stream is still not replay-verified.'],
    },
}


def freeze_payload(family='n7') -> dict:
    spec = FAMILIES[family]
    evidence = spec['evidence']()
    records = evidence[spec['evidence_records_key']]
    if records:
        raise SystemExit(
            f'{family.upper()} already holds {records} outcome records. The contrast matrix must be '
            'frozen before outcomes exist; freezing now would be a post-hoc design, so this refusal '
            'is the point. Analyse with --analyze and label the design as post-inspection if you '
            'proceed deliberately.')
    return {
        'schema': spec['schema'],
        'frozen_at': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'status': spec['status'],
        'outcome_evidence_at_freeze': evidence,
        'pairing_rule': spec['pairing_rule'],
        'matching_window': {'condition': 'home', 'reset_seeds': '86000-86149',
                            'shared_by': spec['shared_by']},
        'multiplicity': {**{f'{name}_family': size for name, size in spec['holm'].items()},
                         'method': 'Holm within each family, both families reported uncorrected as well',
                         'provenance': spec['provenance']},
        'sensitivity_only': spec['sensitivity_only'],
        'held_elsewhere': spec['held_elsewhere'],
        'limitations_written_before_results': spec['limitations'],
        'comparisons': spec['design'](),
    }


def self_hash(payload: dict) -> str:
    body = dict(payload)
    body.pop('content_sha256', None)
    return hashlib.sha256(json.dumps(body, sort_keys=True).encode('utf-8')).hexdigest()


def load_frozen(path: Path) -> dict:
    if not path.is_file():
        raise SystemExit(f'{path} is missing. Run --freeze before --analyze; an analysis whose '
                         'design can be edited afterwards is not a confirmation.')
    payload = ev.read_json(path)
    recorded = payload.get('content_sha256')
    if recorded and recorded != self_hash(payload):
        raise SystemExit(f'{path} changed after it was frozen (recorded {recorded[:12]}, recomputed '
                         f'{self_hash(payload)[:12]}); an edited design is not a frozen one')
    return payload


def state_map(cell: dict) -> dict:
    """env seed -> recorded pre-action state, read once per cell."""
    out = {}
    for record in cell['records']:
        seed = record.get('seed')
        path = cell['directory'] / 'traces' / Path(str(record.get('trace', ''))).name
        if not isinstance(seed, int) or not path.is_file():
            continue
        with np.load(path) as pack:
            out[seed] = {'state': {name: pack[name][0] for name in STATE_FIELDS if name in pack},
                         'success': bool(record.get('success')), 'valid': bool(record.get('valid'))}
    return out


def compare(left: dict, right: dict, spec: dict, sides=('act', 'diffusion')) -> dict:
    """One contrast on matched initial states, named by the family that declared it.

    `sides` decides the column names, so the published N7 CSV keeps its act_/diffusion_ headers
    while a second family gets its own. Everything descriptive comes from the frozen matrix row,
    never from re-reading a node id: the dose used to be parsed out of the cell label, which the real
    'runs/<dir>/<node>' labels broke.
    """
    a_side, b_side = sides
    row = {'family': spec['family'], 'dose_demos': spec['dose_demos'], 'arm': spec['arm'],
           f'{a_side}_cell': left['label'], f'{b_side}_cell': right['label'],
           f'{a_side}_updates': left['updates'], f'{b_side}_updates': right['updates'],
           'budget_match': spec['budget_match']}
    if not left['complete'] or not right['complete']:
        row['status'] = 'INCOMPLETE CELL'
        return row
    shared = sorted(set(left['states']) & set(right['states']))
    unmatched_state, pairs = [], []
    for seed in shared:
        a, b = left['states'][seed], right['states'][seed]
        if set(a['state']) != set(b['state']) or not a['state']:
            unmatched_state.append({'env_seed': seed, 'reason': 'state components differ in kind'})
            continue
        same = all(np.array_equal(a['state'][k], b['state'][k]) for k in a['state'])
        if not same:
            unmatched_state.append({'env_seed': seed, 'reason': 'recorded initial state differs'})
            continue
        if not (a['valid'] and b['valid']):
            continue
        pairs.append((seed, a['success'], b['success']))
    n = len(pairs)
    left_only = sum(1 for _, sa, sb in pairs if sa and not sb)
    right_only = sum(1 for _, sa, sb in pairs if sb and not sa)
    both = sum(1 for _, sa, sb in pairs if sa and sb)
    prd = ev.paired_risk_difference(left_only, right_only, n) if n else None
    row.update({'status': 'ok', 'resets_shared': len(shared), 'states_matched': n,
                'states_not_matched': len(unmatched_state),
                'dropped_for_initial_success_or_missing_trace': len(shared) - n - len(unmatched_state),
                'both_succeed': both, 'both_fail': n - both - left_only - right_only,
                f'discordant_{a_side}_only': left_only, f'discordant_{b_side}_only': right_only,
                f'{a_side}_successes': sum(1 for _, sa, _ in pairs if sa),
                f'{b_side}_successes': sum(1 for _, _, sb in pairs if sb),
                f'risk_difference_{a_side}_minus_{b_side}':
                    None if prd is None else round(prd['estimate'], 6),
                'wald_interval': None if prd is None else [round(v, 6) for v in prd['wald_interval']],
                'cp_bound_interval': None if prd is None else [round(v, 6) for v in prd['cp_bound_interval']],
                'mcnemar_exact_p': None if not n else ev.mcnemar_p_two_sided(left_only, right_only),
                'example_unmatched': unmatched_state[:5]})
    return row


def holm(rows: list[dict], families=None) -> None:
    """Holm adjustment inside each declared family, annotated as a within-study clarification.

    `families` names the families to adjust; it defaults to the N7 pair so an existing call site and
    the published numbers are unchanged. The size used is the number of adjustable members actually
    present, and the declared size is only a label, so a missing cell narrows the family honestly
    rather than silently adjusting against a count that is not there.
    """
    for family in (families or HOLM_FAMILIES):
        members = [r for r in rows if r['family'] == family and r.get('mcnemar_exact_p') is not None]
        size = len(members)
        ordered = sorted(members, key=lambda r: r['mcnemar_exact_p'])
        running = 0.0
        for index, row in enumerate(ordered):
            adjusted = min(1.0, (size - index) * row['mcnemar_exact_p'])
            running = max(running, adjusted)
            row['holm_family_observed'] = size
            row['holm_adjusted_p'] = round(running, 8)
        for row in members:
            row.setdefault('holm_family_observed', size)
            row.setdefault('holm_adjusted_p', None)


def resolve_cell(runs: list[dict], label: str, arm: str, optimizer_seed: int, updates: int):
    """Turn a frozen matrix label into the registered cell it names.

    The label is '<run path>/<node id>' as the design writes it, so the split is on the last slash:
    splitting on the first left 'runs' as the run name, and the node id's own tokens then no longer
    sit where a positional parse expects them. That is what crashed the first real analysis.
    """
    run_name, node = label.rsplit('/', 1)
    found = cell_lookup(runs, run_name, arm, optimizer_seed, updates)
    if found is None:
        return None
    return dict(found, node=node, label=label)


def analyse(matrix: dict, trace_limit: int, family='n7') -> tuple[list[dict], dict]:
    """Run a frozen matrix against the committed cells, on that family's own side names."""
    spec_family = FAMILIES[family]
    if matrix.get('schema') != spec_family['schema']:
        raise SystemExit(f"{spec_family['matrix']} expects schema {spec_family['schema']}, found "
                         f'{matrix.get("schema")!r}; analysing one family through another matrix '
                         'would report the wrong design against the wrong cells')
    a_side, b_side = spec_family['sides']
    runs = ev.load_runs()
    cache: dict[str, dict] = {}

    def prepared(label: str, arm: str, optimizer_seed: int, updates: int) -> dict:
        """Resolve one comparison cell from the frozen matrix's own fields.

        Everything descriptive -- arm, optimizer seed, update count, dose -- is taken from the matrix
        row, never re-parsed out of a node id: the design registers them, and a string that happens to
        have the tokens in another order used to make the analysis crash on its first real cell.
        """
        if label in cache:
            return cache[label]
        cell = resolve_cell(runs, label, arm, optimizer_seed, updates)
        if cell is None:
            prepared_cell = {'label': label, 'complete': False, 'states': {}, 'updates': updates,
                             'reason': 'no such registered cell'}
            cache[label] = prepared_cell
            return prepared_cell
        gate = cell['gate'] or {}
        expected = gate.get('expected')
        complete = (gate.get('verdict') == 'PASS' and gate.get('observed') == expected
                    and len(cell['records']) == (expected or -1))
        states = state_map(cell)
        prepared_cell = {'label': label, 'complete': bool(complete), 'states': states,
                         'updates': updates,
                         'gate': gate.get('verdict'), 'records': len(cell['records']),
                         'expected': expected, 'node': cell['node']}
        cache[label] = prepared_cell
        return prepared_cell

    rows = []
    for spec in matrix['comparisons']:
        left = prepared(spec[f'{a_side}_cell'], spec['arm'], spec[f'{a_side}_optimizer_seed'],
                        spec[f'{a_side}_updates'])
        right = prepared(spec[f'{b_side}_cell'], spec['arm'], spec[f'{b_side}_optimizer_seed'],
                         spec[f'{b_side}_updates'])
        rows.append(compare(left, right, spec, spec_family['sides']))
    holm(rows, spec_family['holm'])
    inventory = {label: {k: v for k, v in cell.items() if k != 'states'} for label, cell in cache.items()}
    return rows, {'cells': inventory, 'family': family,
                  'trace_limit_note': ('state comparison covers every committed '
                                       'record of each prepared cell; no sampling '
                                       'limit was applied' if trace_limit <= 0
                                       else f'limited to {trace_limit} records')}


def report(rows: list[dict], matrix: dict, audit: dict) -> str:
    """Render one family's analysis. The N7 wording and column order are preserved exactly, so the
    published report reproduces byte for byte; a second family supplies its own labels."""
    family = FAMILIES[audit.get('family', 'n7')]
    a_side, b_side = family['sides']
    columns = family['columns']
    a_cell, b_cell = f'{a_side}_cell', f'{b_side}_cell'
    a_disc, b_disc = f'discordant_{a_side}_only', f'discordant_{b_side}_only'
    difference = f'risk_difference_{a_side}_minus_{b_side}'
    lines = [f"# {family['title']}", '']
    if audit.get('provisional'):
        lines.insert(1, f'**Provisional - {audit["provisional"]}.**')
        lines.insert(2, '')
    lines.append(f'Design frozen {matrix["frozen_at"]} ({matrix["status"]}). '
                 f'Matrix sha256 `{matrix.get("content_sha256", "unset")[:16]}`.')
    lines.append('')
    lines.append('## Pairing')
    lines.append('')
    lines.append(f'- {matrix["pairing_rule"]}')
    lines.append(f'- Window: {matrix["matching_window"]["condition"]} / '
                 f'{matrix["matching_window"]["reset_seeds"]}, shared by '
                 f'{matrix["matching_window"]["shared_by"]}.')
    lines.append('')
    lines.append('| cell | gate | records | expected | complete |')
    lines.append('|---|---|---:|---:|---|')
    for label, cell in sorted(audit['cells'].items()):
        lines.append(f'| `{label}` | {cell.get("gate")} | {cell.get("records")} | '
                     f'{cell.get("expected")} | {cell.get("complete")} |')
    lines.append('')
    lines.append('## Comparisons')
    lines.append('')
    lines.append(f'| family | dose | {columns["left"]} | {columns["right"]} | '
                 f'matched | {columns["discordant_left"]} | {columns["discordant_right"]} | '
                 'difference | Wald 95% | CP bound 95% | exact p | Holm p | budget |')
    lines.append('|---|---:|---|---|---:|---:|---:|---:|---|---|---:|---:|---|')
    for row in rows:
        if row['status'] != 'ok':
            lines.append(f'| {row["family"]} | - | `{row[a_cell]}` | `{row[b_cell]}` | '
                         f'- | - | - | - | - | - | - | - | {row["status"]} |')
            continue
        wald = row['wald_interval'] or [None, None]
        cpb = row['cp_bound_interval'] or [None, None]
        lines.append(f'| {row["family"]} | {row["dose_demos"]} | '
                     f'`{row[a_cell]}` | `{row[b_cell]}` | {row["states_matched"]} | '
                     f'{row[a_disc]} | {row[b_disc]} | '
                     f'{row[difference]} | '
                     f'[{wald[0]}, {wald[1]}] | [{cpb[0]}, {cpb[1]}] | {row["mcnemar_exact_p"]} | '
                     f'{row.get("holm_adjusted_p")} | {row["budget_match"]} |')
    lines.append('')
    lines.append('## Reading rules that were fixed before the numbers existed')
    lines.append('')
    for limitation in matrix['limitations_written_before_results']:
        lines.append(f'- {limitation}')
    for held in matrix.get('held_elsewhere') or []:
        lines.append(f'- Held elsewhere, and not re-tested here: {held}')
    lines.append('')
    lines.append(f'- Multiplicity: {matrix["multiplicity"]["method"]}; '
                 f'{matrix["multiplicity"]["provenance"]}.')
    lines.append(f'- Sensitivity only: {matrix["sensitivity_only"]["run"]} on '
                 f'{matrix["sensitivity_only"]["window"]}; {matrix["sensitivity_only"]["rule"]}.')
    lines.append(f'- {family["closing"]}')
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='PF-4 frozen contrast matrices')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--freeze', action='store_true', help='write the design before outcomes exist')
    mode.add_argument('--analyze', action='store_true', help='run the frozen design against committed cells')
    parser.add_argument('--family', default='n7', choices=sorted(FAMILIES),
                        help='which frozen design to write or run; the published N7 outputs are the '
                             'default so an existing invocation is unchanged')
    parser.add_argument('--out', default=None, help='override the stage directory (rehearsal)')
    parser.add_argument('--package', default=None, help='final package root')
    parser.add_argument('--trace-limit', type=int, default=0)
    parser.add_argument('--allow-partial', action='store_true',
                        help='rehearsal only: analyse whatever cells are complete, route the output '
                             'to .runtime and label it provisional')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)

    spec = FAMILIES[args.family]
    a_side, b_side = spec['sides']
    a_cell, b_cell = f'{a_side}_cell', f'{b_side}_cell'
    difference = f'risk_difference_{a_side}_minus_{b_side}'
    out = ev.stage_directory('pf4', args.out, args.package)
    if args.freeze:
        payload = freeze_payload(args.family)
        payload['content_sha256'] = self_hash(payload)
        out.mkdir(parents=True, exist_ok=True)
        target = out / spec['matrix']
        if target.is_file() and not args.overwrite:
            raise SystemExit(f'{target} already exists; a frozen design is not rewritten in place')
        ev.write_json(target, payload)
        declared = ' + '.join(f'{size} {name}' for name, size in spec['holm'].items())
        print(f'PF-4 {args.family} design frozen: {len(payload["comparisons"])} comparisons ({declared})')
        print(f'  outcome evidence at freeze: {payload["outcome_evidence_at_freeze"]}')
        print(f'  written to {target}')
        return 0

    matrix_path = out / spec['matrix']
    if not matrix_path.is_file():
        matrix_path = ev.package_root(args.package) / 'pf4' / spec['matrix']
    matrix = load_frozen(matrix_path)
    rows, audit = analyse(matrix, args.trace_limit, args.family)
    short = [{'comparison': r.get(a_cell), 'status': r['status']} for r in rows
             if r['status'] != 'ok']
    if short and not args.allow_partial:
        raise SystemExit(
            f'PF-4 {args.family}: {len(short)} of {len(rows)} declared comparisons are not '
            f'complete cells ({short[:3]}). A published matrix is analysed whole or not at all: '
            'publishing the subset that happens to be ready is how a family of eight quietly '
            'becomes a family of three. Pass --allow-partial for a rehearsal, which writes to '
            '.runtime and is labelled provisional.')
    prefix = spec['prefix']
    if args.allow_partial:
        out = ev.ROOT / f'.runtime/pf4_{args.family}_partial'
        audit['provisional'] = ('rehearsal: ' + f'{len(short)} of {len(rows)} declared comparisons '
                                'lacked a complete cell; nothing here is a final result'
                                if short else 'rehearsal run over complete cells')
    ev.prepare_out_dir(out, args.overwrite or bool(args.allow_partial), stage='pf4')
    ev.write_json(out / f'{prefix}_PAIRING_AUDIT.json', {
        'generated': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'matrix': {'frozen_at': matrix['frozen_at'], 'content_sha256': matrix.get('content_sha256'),
                   'outcome_evidence_at_freeze': matrix['outcome_evidence_at_freeze']},
        **audit})
    if rows and any(r['status'] == 'ok' for r in rows):
        ev.write_csv(out / f'{prefix}_MATCHED_COMPARISONS.csv', rows, list(rows[0].keys()))
        (out / f'{prefix}_MATCHED_REPORT.md').write_text(report(rows, matrix, audit), encoding='utf-8')
        if not args.allow_partial and not args.out:
            ev.write_index(ev.package_root(args.package))
    else:
        print(f'PF-4: no comparison could be run yet; every {args.family} cell still needs a PASS '
              'gate at full count. Nothing was written to the reports package.')
    for row in rows:
        print(f'  {row["family"]:26s} {row[a_cell].split("/")[-1]} vs '
              f'{row[b_cell].split("/")[-1]}: {row["status"]}'
              + ('' if row['status'] != 'ok' else
                 f' matched={row["states_matched"]} diff={row[difference]} '
                 f'p={row["mcnemar_exact_p"]} holm={row.get("holm_adjusted_p")}'))
    print(f'  written to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
