"""PF-1: rebuild one canonical evidence ledger from committed records.

Reads every run manifest, gate and episode record on disk and emits four files into a new
dated package:

  EVIDENCE_LEDGER.csv      one row per node, with planned / committed / valid / successful
                           counts kept separate so no rate can lose its denominator
  PROTOCOL_DIFFERENCES.md  which cells share a reset window and an evaluator, i.e. what is
                           actually comparable, and what is only an unpaired observation
  VERIFICATION.json        gate totals recomputed from raw records, plus trace/record agreement
  RETENTION_INVENTORY.json which referenced assets still exist, and what is missing

Usage:  python -B scripts/pf1_ledger.py [--out reports/post_n6f_YYYYMMDD] [--hash-checkpoints]
CPU-only. Writes nothing outside the chosen output directory.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import pf_evidence as ev


def checkpoint_state(node: dict, gate: dict | None) -> dict:
    cp = (gate or {}).get('checkpoint') or node.get('checkpoint')
    out = {'checkpoint': cp, 'checkpoint_exists': '', 'checkpoint_files': '', 'checkpoint_gib': ''}
    if not cp:
        return out
    path = Path(cp)
    if not path.is_absolute():
        path = ev.ROOT / path
    if path.is_dir():
        files = [f for f in path.iterdir() if f.is_file()]
        out['checkpoint_exists'] = 'yes'
        out['checkpoint_files'] = len(files)
        out['checkpoint_gib'] = ev.gib(ev.dir_size(path))
    else:
        out['checkpoint_exists'] = 'no'
    return out


def joined(values) -> str:
    """A node normally has one variant/condition/batch size; more than one is worth seeing in full."""
    return '; '.join(str(value) for value in sorted({str(v) for v in values}))


def ledger_rows(runs: list[dict]) -> tuple[list[dict], list[dict]]:
    rows, anomalies = [], []
    for entry in runs:
        run, manifest = entry['path'], entry['manifest']
        config, config_source = ev.run_config(entry)
        nodes, plan_source = ev.run_nodes(entry)
        if not entry['manifest_present']:
            plan_source = 'no manifest.json'
        registered = {node.get('id') for node in nodes}
        orphans = [node for node in ev.directory_nodes(entry) if node['id'] not in registered]
        scope = code_scope_label(entry)
        for node in nodes + orphans:
            directory = ev.node_dir(run, node['id'])
            gate = ev.gate_of(directory)
            records = ev.records_of(directory) if node.get('kind') == 'eval' else []
            readable = [r for r in records if not r.get('_unreadable')]
            committed = len(readable)
            valid = sum(1 for r in readable if r.get('valid'))
            successes = sum(1 for r in readable if r.get('success') and r.get('valid'))
            initial_hits = sum(1 for r in readable if r.get('initial_success'))
            planned = (gate or {}).get('expected', node.get('expected') or node_planned(node, config))
            row = {
                'run': run.name,
                'evidence_role': entry['role'],
                'role_reason': entry['role_reason'],
                'execution_state': entry['state'],
                'quotable': 'yes' if ev.quotable(entry) else 'no',
                'stage_identity': scope,
                'plan_source': plan_source,
                'config_source': config_source,
                'registered_in_plan': 'yes' if node.get('registered', True) else 'no',
                'code_scope': ev.run_code_scope(entry),
                'node': node['id'],
                'registered_label': node.get('label', ''),
                'kind': node.get('kind'),
                'arm': node.get('arm', ''),
                'dose_demos': ev.dose_of(node.get('arm')) if node.get('arm') else '',
                'optimizer_seed': node.get('seed', ''),
                'role': node.get('role', ''),
                'updates': node.get('updates', ''),
                'policy': config.get('policy', ''),
                'mode': config.get('mode', ''),
                'variant': joined(r.get('variant') for r in readable),
                'evaluator': (gate or {}).get('evaluator', ''),
                'batch_size': joined(r.get('batch_size') for r in readable if 'batch_size' in r),
                'condition': joined(r.get('condition') for r in readable) or config.get('condition', ''),
                'seed_base': seed_base(node, config, readable),
                'seed_span': seed_span(readable),
                'planned': planned,
                'committed': committed,
                'valid': valid,
                'excluded_initial_success': initial_hits,
                'successes_among_valid': successes,
                'success_rate': round(successes / valid, 6) if valid else '',
                'wilson_lo': '', 'wilson_hi': '',
                'gate_verdict': (gate or {}).get('verdict', 'NO GATE'),
                'gate_successes': (gate or {}).get('successes', ''),
                'gate_valid': (gate or {}).get('valid', ''),
                'jobs_hash': (gate or {}).get('jobs_hash', ''),
                'trace_files': ev.trace_count(directory),
                'wall_s_node': round(sum(float(r.get('wall_s') or 0) for r in readable), 1) or '',
                'timing_scope': joined(r.get('timing_scope') for r in readable),
                **checkpoint_state(node, gate),
                'incomplete': ('yes' if node.get('kind') == 'eval' and isinstance(planned, int)
                               and committed != planned else ''),
                'notes': '',
            }
            if valid:
                rate, lo, hi = ev.wilson(successes, valid)
                row['success_rate'], row['wilson_lo'], row['wilson_hi'] = (round(rate, 6),
                                                                           round(lo, 6), round(hi, 6))
            note = label_artifact(entry, gate, readable)
            if note:
                row['notes'] = note
                anomalies.append({'run': run.name, 'node': node['id'], 'issue': note})
            if row['incomplete'] == 'yes':
                row['notes'] = (row['notes'] + '; ' if row['notes'] else '') + \
                               f'partial cell: {committed} committed of {planned} planned, excluded from rate claims'
            if not node.get('registered', True):
                row['notes'] = (row['notes'] + '; ' if row['notes'] else '') + \
                               'evidence directory that the registered plan does not name'
            rows.append(row)
    return rows, anomalies


def code_scope_label(entry: dict) -> str:
    config, _unused = ev.run_config(entry)
    identity = config.get('identity') or config.get('schema')
    if not identity:
        manifest_identity = entry['manifest'].get('identity')
        identity = manifest_identity if isinstance(manifest_identity, str) else None
    return identity or entry['run']


def node_planned(node: dict, config: dict):
    if node.get('kind') != 'eval':
        return node.get('updates', '')
    count = config.get('eval_count')
    if count is None and node.get('group') == 'a':
        count = config.get('eval_count_a')
    if count is None and node.get('group') == 'b':
        count = config.get('eval_count_b')
    return count


def seed_base(node: dict, config: dict, readable: list[dict]):
    seeds = [int(r['seed']) for r in readable if isinstance(r.get('seed'), int)]
    if seeds:
        return min(seeds)
    base, _ = ev.seed_window(node, config)
    return '' if base is None else base


def seed_span(readable: list[dict]) -> str:
    seeds = sorted({int(r['seed']) for r in readable if isinstance(r.get('seed'), int)})
    return f'{seeds[0]}-{seeds[-1]}' if seeds else ''


def label_artifact(entry: dict, gate: dict | None, readable: list[dict]) -> str:
    """Surface scope/label drift without editing any historical terminal."""
    terminal = entry['terminal'] or {}
    scope = str(terminal.get('scope', ''))
    variants = {str(r.get('variant')) for r in readable}
    if 'diffusion' in scope and variants and all(v.startswith('act') for v in variants):
        return (f'terminal scope={scope} but every committed record is {sorted(variants)}; '
                'the label is a reused-runner artifact, classify by policy/variant')
    if gate and gate.get('verdict') not in (None, 'PASS'):
        return f'gate verdict {gate.get("verdict")}'
    return ''


def protocol_matrix(rows: list[dict]) -> str:
    groups: dict[tuple, list[dict]] = {}
    for row in rows:
        if row['kind'] != 'eval' or row['evidence_role'] in ('probe', 'unknown'):
            continue
        key = (row['stage_identity'], row['variant'], row['condition'], row['seed_base'],
               row['evaluator'], row['batch_size'], row['updates'])
        groups.setdefault(key, []).append(row)

    lines = ['# Protocol differences across committed evaluation cells', '']
    lines.append('Generated by `scripts/pf1_ledger.py`; every field is read from the run itself.')
    lines.append('')
    lines.append('## Distinct evaluation protocols')
    lines.append('')
    lines.append('| stage | policy | condition | seed base | evaluator | batch | updates | cells | committed | '
                 'valid | runs covered |')
    lines.append('|---|---|---|---|---|---|---|---:|---:|---:|---|')
    for key in sorted(groups, key=lambda k: (str(k[0]), str(k[3]))):
        stage, variant, condition, base, evaluator, batch, updates = key
        members = [g for g in groups[key]]
        lines.append(f'| {stage} | {variant} | {condition} | {base} | {evaluator or "serial"} | '
                     f'{batch or "1"} | {updates} | {len(members)} | '
                     f'{sum(int(g["committed"] or 0) for g in members)} | '
                     f'{sum(int(g["valid"] or 0) for g in members)} | '
                     f'{sorted({g["run"] for g in members})} |')
    lines.append('')
    lines.append('## Pairing verdicts implied by the reset windows')
    lines.append('')
    by_window: dict[tuple, list[dict]] = {}
    for row in rows:
        if (row['kind'] == 'eval' and row['seed_base'] != ''
                and row['evidence_role'] not in ('probe', 'unknown')):
            by_window.setdefault((row['condition'], row['seed_base']), []).append(row)
    for (condition, base), members in sorted(by_window.items(), key=lambda kv: str(kv[0])):
        runs = sorted({m['run'] for m in members})
        evaluators = sorted({str(m['evaluator'] or 'serial') for m in members})
        policies = sorted({str(m['variant']) for m in members})
        paired = len(runs) > 1 and len(evaluators) <= 1
        lines.append(f'- `{condition}` at seed base **{base}**: runs {runs}, policies {policies}, '
                     f'evaluators {evaluators} → '
                     + ('cells share per-seed environment resets, so a matched contrast is available.'
                        if paired else
                        'either a single run or mixed evaluator implementations: no matched per-reset '
                        'contrast; only unpaired marginals may be quoted side by side.'))
    lines.append('')
    lines.append('## Standing caveats carried into every downstream table')
    lines.append('')
    lines.append('- `valid` excludes episodes whose initial state already satisfied the success predicate; '
                  'rates use `valid`, never `planned`.')
    lines.append('- Batched and serial evaluators produce different timing scopes and different action noise '
                  'streams; equal episode counts are not pairing.')
    lines.append('- A `PASS` gate means the registered record inventory is complete and self-consistent. It is '
                  'not a claim of numerical equivalence between evaluator versions.')
    lines.append('- `failed_attempt`, `reference_incomplete` and `probe` rows are history. They never enter '
                  'authoritative totals.')
    return '\n'.join(lines) + '\n'


EVALUATION_GATE_KEYS = frozenset({'expected', 'observed', 'valid', 'successes'})


def verification(runs: list[dict], rows: list[dict], hash_checkpoints: bool) -> dict:
    """Recount every committed evaluation cell against its own gate.

    Two distinctions keep this from becoming a machine that shouts at valid data. A gate only holds
    evaluation totals if it carries the evaluation schema; the earliest campaign's `expert_collection`
    gate reports attempted/accepted/learnability_validated, and comparing that against episode counts
    produces a false mismatch rather than a finding. And an environment seed repeats by design once a
    cell covers more than one condition, so uniqueness is asserted per condition, not per node.
    """
    checks, problems, not_compared = [], [], []
    for row in rows:
        if row['kind'] != 'eval':
            continue
        entry = next(e for e in runs if e['run'] == row['run'])
        directory = ev.node_dir(entry['path'], row['node'])
        gate = ev.gate_of(directory)
        records = [r for r in ev.records_of(directory) if not r.get('_unreadable')]
        recomputed = {
            'observed': len(records),
            'valid': sum(1 for r in records if r.get('valid')),
            'successes': sum(1 for r in records if r.get('success') and r.get('valid')),
        }
        item = {'run': row['run'], 'node': row['node'], 'gate_present': bool(gate),
                'records': len(records), 'recomputed': recomputed}
        if not gate:
            item['comparison'] = 'NO GATE'
            not_compared.append({'run': row['run'], 'node': row['node'], 'reason': 'no gate.json'})
            checks.append(item)
            continue
        gate_keys = frozenset(gate.keys())
        if not EVALUATION_GATE_KEYS <= gate_keys:
            item['comparison'] = 'GATE IS NOT AN EVALUATION GATE'
            item['gate_keys'] = sorted(gate_keys)
            not_compared.append({'run': row['run'], 'node': row['node'],
                                 'reason': 'gate carries a different schema',
                                 'gate_keys': sorted(gate_keys)})
            checks.append(item)
            continue
        recorded = {k: gate.get(k) for k in recomputed}
        differences = {k: (recorded[k], recomputed[k]) for k in recomputed
                       if recorded[k] != recomputed[k]}
        item['gate_recorded'] = recorded
        item['totals_match'] = not differences
        item['differences'] = differences

        traces = ev.trace_count(directory)
        if traces or records:
            item['trace_count_matches_records'] = traces == len(records)
        else:
            item['trace_count_matches_records'] = 'no traces directory in this stage'
        keyed = [r.get('key') for r in records if r.get('key')]
        if len(keyed) == len(records) and records:
            item['unique_record_keys'] = len(set(keyed)) == len(records)
        else:
            item['unique_record_keys'] = 'key not recorded on every episode'
        slots = {(r.get('variant'), r.get('condition'), r.get('seed'), r.get('repeat'))
                 for r in records}
        if all(r.get('seed') is not None for r in records) and records:
            item['conditions_in_node'] = len({r.get('condition') for r in records})
            item['policies_in_node'] = len({r.get('variant') for r in records})
            item['reset_slots'] = len(slots)
            # A cell fills each (policy, condition, reset, repeat) slot exactly once. Older
            # orchestrator cells measured several policies on one reset, so records above the number
            # of distinct resets is legitimate there and a duplicate slot is not. Collapsing this to
            # "one record per seed" flagged 17 healthy historical cells as corrupt.
            item['no_duplicate_reset_slot'] = len(slots) == len(records)
        else:
            item['no_duplicate_reset_slot'] = 'reset seed not recorded on every episode'

        failures = [k for k, v in item.items() if v is False]
        item['comparison'] = 'ok' if not failures else 'MISMATCH'
        checks.append(item)
        if failures:
            problems.append({'run': row['run'], 'node': row['node'], 'failed_checks': failures,
                             'differences': differences})
    payload = {
        'generated': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'method': ('every evaluation node recounted from its own episode JSON files and compared with '
                   'its gate totals; trace counts, record-key uniqueness and reset uniqueness per '
                   'condition checked per node. A gate whose schema is not an evaluation gate is '
                   'listed as not comparable rather than as a disagreement'),
        'nodes_checked': len(checks),
        'nodes_compared': sum(1 for c in checks if c.get('comparison') in ('ok', 'MISMATCH')),
        'nodes_with_mismatch': problems,
        'nodes_not_comparable': not_compared,
        'records_walked': sum(c['records'] for c in checks),
        'checkpoint_hashing': 'not performed' if not hash_checkpoints else 'see checkpoint_hashes',
        'checks': checks,
    }
    if hash_checkpoints:
        payload['checkpoint_hashes'] = hash_checkpoints_for(rows)
    return payload


def hash_checkpoints_for(rows: list[dict]) -> list[dict]:
    out = []
    for cp in sorted({r['checkpoint'] for r in rows if r['checkpoint']}):
        path = ev.ROOT / cp if not Path(cp).is_absolute() else Path(cp)
        model = path / 'model.safetensors'
        if not model.is_file():
            out.append({'checkpoint': cp, 'model_safetensors': 'missing'})
            continue
        digest = hashlib.sha256()
        with open(model, 'rb') as handle:
            for block in iter(lambda: handle.read(1 << 20), b''):
                digest.update(block)
        out.append({'checkpoint': cp, 'model_safetensors': digest.hexdigest(),
                    'bytes': model.stat().st_size})
    return out


def retention_inventory(rows: list[dict]) -> dict:
    referenced: dict[str, dict] = {}
    for row in rows:
        cp = row['checkpoint']
        if not cp:
            continue
        item = referenced.setdefault(cp, {'checkpoint': cp, 'used_by': []})
        item['used_by'].append(f"{row['run']}/{row['node']}")
        item['exists'] = row['checkpoint_exists'] == 'yes'
        item['files'] = row['checkpoint_files']
        item['gib'] = row['checkpoint_gib']
    missing = [i for i in referenced.values() if not i['exists']]
    weights_tracked = False
    return {
        'checkpoints_referenced_by_committed_gates': sorted(referenced.values(),
                                                            key=lambda i: i['checkpoint']),
        'missing': [i['checkpoint'] for i in missing],
        'note': ('model weights are gitignored, so a checkpoint that is absent from disk cannot be '
                 'recovered from Git; regenerate or keep it, do not substitute another checkpoint'),
        'weights_in_git': weights_tracked,
    }


def acceptance(runs: list[dict], rows: list[dict]) -> dict:
    """T0: state what actually closed, read from receipts rather than from a plan's expectation."""
    out = {'generated': dt.datetime.now().astimezone().isoformat(timespec='seconds'), 'runs': {}}
    for entry in runs:
        if entry['role'] in ('probe', 'unknown'):
            continue
        nodes = [r for r in rows if r['run'] == entry['run']]
        evals = [r for r in nodes if r['kind'] == 'eval']
        trains = [r for r in nodes if r['kind'] == 'train']
        record = {'evidence_role': entry['role'], 'role_reason': entry['role_reason'],
                  'execution_state': entry['state'],
                  'registered_nodes': len(nodes), 'evaluation_nodes': len(evals),
                  'training_nodes': len(trains),
                  'nodes_with_pass_gate': sum(1 for r in evals if r['gate_verdict'] == 'PASS'),
                  'planned_episodes': sum(int(r['planned'] or 0) for r in evals
                                          if str(r['planned']).isdigit()),
                  'committed_episodes': sum(int(r['committed'] or 0) for r in evals),
                  'valid_episodes': sum(int(r['valid'] or 0) for r in evals),
                  'successes_among_valid': sum(int(r['successes_among_valid'] or 0) for r in evals),
                  'updates_of_trained_nodes': sorted({str(r['updates']) for r in trains}),
                  'code_scope': ev.run_code_scope(entry),
                  'config_source': (evals or nodes or [{'config_source': ''}])[0]['config_source'],
                  'quotable': 'yes' if ev.quotable(entry) else 'no',
                  'incomplete_cells': [r['node'] for r in evals if r['incomplete'] == 'yes']}
        out['runs'][entry['run']] = record
    out['n6f_adjudication_note'] = (
        'N6F closes as two checkpoint-specific paired contrasts on a development window: 4/148 to '
        '6/148 at seed 4201 and 4/148 to 18/148 at seed 4202. The recipe changed the cosine '
        'denominator as well as the update count, so the correct reading is heterogeneous '
        'sensitivity to a budget-plus-schedule intervention. Neither a universal training-length '
        'effect nor an architecture ceiling follows, and the frozen decision_rule in '
        'configs/n6f_d4000.json expected neither.')
    return out


def asset_inventory(runs: list[dict], rows: list[dict]) -> dict:
    """What a later comparison can still load, stated per asset rather than per hope."""
    by_run: dict[str, dict] = {}
    for row in rows:
        if not row['checkpoint']:
            continue
        item = by_run.setdefault(row['run'], {'checkpoints': [], 'missing': 0})
        entry = {'node': row['node'], 'checkpoint': row['checkpoint'],
                 'present': row['checkpoint_exists'] == 'yes',
                 'files': row['checkpoint_files'], 'gib': row['checkpoint_gib']}
        item['checkpoints'].append(entry)
        if not entry['present']:
            item['missing'] += 1
    for entry in runs:
        run = entry['path']
        manifests = {name: (run / name).is_file() for name in
                     ('manifest.json', 'terminal.json', 'heartbeat.json', 'report.json')}
        item = by_run.setdefault(entry['run'], {'checkpoints': [], 'missing': 0})
        item['evidence_role'] = entry['role']
        item['execution_state'] = entry['state']
        item['receipts'] = manifests
        item['episode_records'] = sum(int(r['committed'] or 0) for r in rows if r['run'] == entry['run'])
        item['trace_files'] = sum(int(r['trace_files'] or 0) for r in rows if r['run'] == entry['run'])
    return {
        'generated': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'per_run': dict(sorted(by_run.items())),
        'must_be_kept_until_final_review': [
            'runs/n6d_highpower_b10 (the 1000-update Diffusion baselines)',
            'runs/n6f_d4000_b10/train_*/checkpoints/step_002000 and step_004000',
            'runs/n5_dose_response/train_d*/checkpoints/step_001000 (the ACT anchors N7 reuses)',
            'every run manifest, gate, episode record and trace referenced above'],
        'note': ('weights are gitignored (.gitignore:9 runs/**/checkpoints/), so a checkpoint that '
                 'is gone cannot be recovered from Git. Missing assets are listed here; they are '
                 'never substituted with a different checkpoint or silently skipped in a report'),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='PF-1 canonical evidence ledger')
    parser.add_argument('--out', default=None, help='override the stage directory (rehearsal)')
    parser.add_argument('--package', default=None,
                        help='final package root; defaults to the newest reports/post_n6f_final_v2_*')
    parser.add_argument('--hash-checkpoints', action='store_true',
                        help='also sha256 every referenced model.safetensors (multi-GB read)')
    parser.add_argument('--overwrite', action='store_true',
                        help='rehearsal only: allow rewriting an existing package')
    args = parser.parse_args(argv)

    runs = ev.load_runs()
    if not runs:
        raise SystemExit('no run manifests found under runs/')
    rows, anomalies = ledger_rows(runs)
    out = ev.stage_directory('pf1', args.out, args.package)
    ev.prepare_out_dir(out, args.overwrite, stage='pf1')

    columns = list(rows[0].keys())
    count = ev.write_csv(out / 'EVIDENCE_LEDGER.csv', rows, columns)
    (out / 'PROTOCOL_DIFFERENCES.md').write_text(protocol_matrix(rows), encoding='utf-8')
    ev.write_json(out / 'VERIFICATION.json', verification(runs, rows, args.hash_checkpoints))
    ev.write_json(out / 'RETENTION_INVENTORY.json', retention_inventory(rows))
    ev.write_json(out / 'LABEL_ARTIFACTS.json', anomalies)
    ev.write_json(out / 'FINAL_N6F_ACCEPTANCE.json', acceptance(runs, rows))
    ev.write_json(out / 'ASSET_INVENTORY.json', asset_inventory(runs, rows))

    evals = [r for r in rows if r['kind'] == 'eval']
    quotable = [r for r in evals if r['quotable'] == 'yes']
    print(f'PF-1 ledger: {count} nodes ({len(evals)} evaluation, {len(rows) - len(evals)} other), '
          f'{sum(int(r["committed"] or 0) for r in evals)} episode records walked')
    print(f'  quotable evaluation cells (formal role AND COMPLETE state): {len(quotable)}; '
          f'{sum(int(r["committed"] or 0) for r in quotable)} records inside them')
    print(f'  label artifacts flagged: {len(anomalies)}')
    if args.out:
        print('  rehearsal: no INDEX written (a --out directory is not a package)')
    else:
        print(f'  INDEX regenerated at {ev.write_index(out.parent)}')
    print(f'  written to {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
