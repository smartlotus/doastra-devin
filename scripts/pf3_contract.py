"""PF-3: contract audit of the paths added after the N1 audit, recomputed from raw arrays.

N1 checked the student learning/evaluation contract on the original ACT campaign. The Diffusion
learner, the batched rollout and the resume/receipt plumbing came later and were never audited
as a set. This package re-derives, from the committed trace npz files rather than from the
recorder's own helpers:

  predicate        dxy / yaw_error_deg recomputed from block and target geometry, then
                   initial / success / valid / timeout re-derived and compared to the record
  episode end      a success must end the episode on the step that hit the predicate
  trace schema     array lengths against the recorded step count and the time base
  constant batch   one batch size per node and the expected number of batch groups
  action payload   shape, dtype and range of what was actually handed to the simulator
  checkpoint pin   the gate's checkpoint still exists and still hashes to what was recorded
  label agreement  config policy vs record variant vs terminal scope vs gate evaluator
  timing boundary  batched wall_s is a batch measurement shared by its slots, not a latency

Usage:  python -B scripts/pf3_contract.py [--limit 40] [--runs a,b] [--hash-checkpoints]
Read-only over runs/. No torch import, no GPU, no lock.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import math
from pathlib import Path

import numpy as np

import pf_evidence as ev

DEFAULT_RUNS = ('n6c_batched_eval_b10', 'n6d_highpower_b10', 'n6e_highpower_b11', 'n6f_d4000_b10')
TOL = 1e-9
XY_TOL = 1e-12


def yaw_error(a, b):
    return abs(math.degrees(math.atan2(math.sin(a - b), math.cos(a - b))))


def load_pack(path: Path) -> dict:
    with np.load(path) as pack:
        return {key: pack[key] for key in pack.files}


def audit_record(directory: Path, record: dict, max_steps: int) -> list[str]:
    failures = []
    trace = directory / 'traces' / Path(str(record.get('trace', ''))).name
    if not trace.is_file():
        return [f'trace file absent for seed {record.get("seed")}']
    pack = load_pack(trace)
    steps = int(record.get('steps', -1))
    for key in ('block_xy', 'target_xy', 'block_yaw', 'target_yaw', 'ee_xy', 'dxy',
                'yaw_error_deg', 'coverage', 't', 'action_xy'):
        if key not in pack:
            failures.append(f'seed {record["seed"]}: missing array {key}')
    if failures:
        return failures

    states = len(pack['dxy'])
    if states != steps + 1:
        failures.append(f'seed {record["seed"]}: {states} states for {steps} steps')
    if pack['action_xy'].shape[0] != steps:
        failures.append(f'seed {record["seed"]}: {pack["action_xy"].shape[0]} actions for {steps} steps')
    expected_t = np.arange(states) * .1
    if not np.array_equal(pack['t'], expected_t):
        failures.append(f'seed {record["seed"]}: time base is not 0.1 s per step')

    recomputed_dxy = np.linalg.norm(pack['block_xy'] - pack['target_xy'], axis=1)
    if np.max(np.abs(recomputed_dxy - pack['dxy'])) > XY_TOL:
        failures.append(f'seed {record["seed"]}: stored dxy disagrees with block minus target geometry')
    recomputed_yaw = np.array([yaw_error(b, g) for b, g in zip(pack['block_yaw'], pack['target_yaw'])])
    if np.max(np.abs(recomputed_yaw - pack['yaw_error_deg'])) > TOL:
        failures.append(f'seed {record["seed"]}: stored yaw error disagrees with the registered predicate')

    hit = (pack['dxy'] <= .015) & (pack['yaw_error_deg'] <= 5)
    initial = bool(hit[0])
    success = bool(np.any(hit[1:]))
    if initial != bool(record.get('initial_success')):
        failures.append(f'seed {record["seed"]}: initial_success {record.get("initial_success")} '
                        f'but the arrays give {initial}')
    if (not initial) != bool(record.get('valid')):
        failures.append(f'seed {record["seed"]}: valid flag does not equal not-initial-success')
    if success != bool(record.get('success')):
        failures.append(f'seed {record["seed"]}: success {record.get("success")} but the arrays give '
                        f'{success}')
    if ((not success) and steps >= max_steps) != bool(record.get('timeout')):
        failures.append(f'seed {record["seed"]}: timeout flag inconsistent with the step count')
    if success:
        first = int(np.argmax(hit[1:])) + 1
        if first != steps:
            failures.append(f'seed {record["seed"]}: predicate first satisfied at step {first} of {steps}; '
                            'a success is supposed to end the episode on that step')
    final = states - 1
    for field, value in (('final_dxy', pack['dxy'][final]),
                         ('final_yaw_error_deg', pack['yaw_error_deg'][final]),
                         ('coverage', pack['coverage'][final])):
        if abs(float(record.get(field, 0.0)) - float(value)) > TOL:
            failures.append(f'seed {record["seed"]}: {field} does not match the last trace state')
    offset = pack['block_xy'][final] - pack['target_xy'][final]
    if abs(float(record.get('final_dx', 0.0)) - float(offset[0])) > TOL or \
            abs(float(record.get('final_dy', 0.0)) - float(offset[1])) > TOL:
        failures.append(f'seed {record["seed"]}: final_dx/final_dy do not match the last trace state')
    if pack['action_xy'].shape[1] != 2:
        failures.append(f'seed {record["seed"]}: the recorded action vector has '
                        f'{pack["action_xy"].shape[1]} columns, not the 2 the contract names')
    if not np.isfinite(pack['action_xy']).all():
        failures.append(f'seed {record["seed"]}: a recorded action value is not finite')
    if pack['action_xy'].dtype != np.dtype('float32'):
        failures.append(f'seed {record["seed"]}: action dtype is {pack["action_xy"].dtype}, not '
                        'float32 as written')
    return failures


def action_range(directory: Path, record: dict) -> dict:
    """Descriptive range of the physical action actually handed to the simulator.

    The recorded action is an absolute planar target in simulator metres after postprocessing - not
    a normalised delta - and no registered bound for it exists in this repository, so this reports
    the observed span instead of judging it against an invented one. The live path already rejects a
    non-2-vector or non-finite action at every step (`src/spatial/backend.py:120`).
    """
    trace = directory / 'traces' / Path(str(record.get('trace', ''))).name
    if not trace.is_file():
        return {}
    with np.load(trace) as pack:
        values = pack['action_xy']
    if not len(values):
        return {}
    return {'columns': int(values.shape[1]), 'dtype': str(values.dtype),
            'min': [round(float(v), 6) for v in values.min(axis=0)],
            'max': [round(float(v), 6) for v in values.max(axis=0)],
            'finite': bool(np.isfinite(values).all()),
            'contract': ('absolute planar target in simulator metres; no registered bound exists in '
                         'this repository, so the span is reported and not judged')}


def audit_node(entry: dict, node: dict, limit: int, hash_checkpoints: bool) -> dict:
    directory = ev.node_dir(entry['path'], node['id'])
    gate = ev.gate_of(directory)
    records = [r for r in ev.records_of(directory) if not r.get('_unreadable')]
    config, config_source = ev.run_config(entry)
    max_steps = int((gate or {}).get('max_steps') or config.get('max_steps') or 1000)
    sample = records if limit <= 0 else records[:limit]
    failures = []
    ranges = []
    for record in sample:
        failures += audit_record(directory, record, max_steps)
        ranges.append(action_range(directory, record))
    spans = [r for r in ranges if r]

    batches = sorted({record.get('batch_size') for record in records if 'batch_size' in record})
    seeds = [int(r['seed']) for r in records if isinstance(r.get('seed'), int)]
    groups = sorted({(seed - min(seeds)) // 10 for seed in seeds}) if seeds else []
    wall = sorted({round(float(record.get('wall_s') or 0), 6) for record in records})
    elapsed = ev.read_json(directory / 'elapsed.json') if (directory / 'elapsed.json').is_file() else {}
    checkpoint = (gate or {}).get('checkpoint', '')
    path = Path(checkpoint) if checkpoint and Path(checkpoint).is_absolute() else ev.ROOT / checkpoint
    pin = {'recorded_path': checkpoint, 'exists': bool(checkpoint) and path.is_dir()}
    if hash_checkpoints and checkpoint:
        model = path / 'model.safetensors'
        pin['model_safetensors_present'] = model.is_file()
        if model.is_file():
            digest = hashlib.sha256()
            with open(model, 'rb') as handle:
                for block in iter(lambda: handle.read(1 << 20), b''):
                    digest.update(block)
            recorded = elapsed.get('checkpoint_hash') or (gate or {}).get('checkpoint_hash') or \
                next((r.get('checkpoint_hash') for r in records if r.get('checkpoint_hash')), None)
            pin['recomputed_hash'] = digest.hexdigest()
            pin['recorded_hash'] = recorded
            pin['matches_recorded'] = (recorded == digest.hexdigest()) if recorded else 'no recorded hash'

    variants = sorted({str(r.get('variant')) for r in records})
    scope = str((entry['terminal'] or {}).get('scope', ''))
    labels = {'config_policy': config.get('policy', ''), 'config_mode': config.get('mode', ''),
              'record_variants': variants, 'terminal_scope': scope,
              'gate_evaluator': (gate or {}).get('evaluator', ''), 'batch_sizes': batches}
    label_conflict = bool('diffusion' in scope and variants and all(v.startswith('act') for v in variants))
    return {'run': entry['run'], 'node': node['id'], 'records_committed': len(records),
            'records_audited': len(sample),
            'audit_coverage': 'full' if len(sample) == len(records) else 'sampled',
            'gate_verdict': (gate or {}).get('verdict'),
            'config_source': config_source,
            'action_span': {'audited_records': len(spans),
                            'columns': sorted({s['columns'] for s in spans}),
                            'dtypes': sorted({s['dtype'] for s in spans}),
                            'all_finite': all(s['finite'] for s in spans) if spans else None,
                            'min_per_column': [round(min(s['min'][i] for s in spans), 5)
                                               for i in range(2)] if spans else [],
                            'max_per_column': [round(max(s['max'][i] for s in spans), 5)
                                               for i in range(2)] if spans else [],
                            'contract': 'absolute planar target in simulator metres; no registered '
                                        'bound exists, so the span is reported and not judged'},
            'array_and_predicate_failures': failures,
            'recorded_batch_size_field_constant': len(batches) <= 1, 'batch_sizes': batches,
            'batch_groups': len(groups),
            'distinct_batched_wall_s': len(wall),
            'node_wall_s_from_elapsed': elapsed.get('seconds', elapsed.get('wall_s')),
            'sum_of_record_wall_s': round(sum(float(r.get('wall_s') or 0) for r in records), 3),
            'checkpoint_pin': pin, 'labels': labels, 'label_conflict': label_conflict}


def summarise(results: list[dict], hash_checkpoints: bool) -> dict:
    audited = [r for r in results if r['records_audited']]
    hard = [r for r in audited if r['array_and_predicate_failures']]
    conflicts = [r for r in audited if r['label_conflict']]
    nonconstant = [r for r in audited if not r['recorded_batch_size_field_constant']]
    broken_pin = [r for r in audited if not r['checkpoint_pin']['exists']]
    hash_bad = [r for r in audited
                if r['checkpoint_pin'].get('matches_recorded') not in (None, 'no recorded hash', True)]
    return {
        'generated': dt.datetime.now().astimezone().isoformat(timespec='seconds'),
        'nodes_audited': len(audited),
        'records_audited': sum(r['records_audited'] for r in audited),
        'nodes_with_array_or_predicate_disagreement': [
            {'run': r['run'], 'node': r['node'], 'failures': r['array_and_predicate_failures'][:12],
             'failure_count': len(r['array_and_predicate_failures'])} for r in hard],
        'nodes_with_label_conflict': [{'run': r['run'], 'node': r['node'], **r['labels']} for r in conflicts],
        'nodes_whose_recorded_batch_field_is_not_constant': [
            {'run': r['run'], 'node': r['node'], 'sizes': r['batch_sizes']} for r in nonconstant],
        'coverage': {'nodes': len(audited),
                     'records_committed': sum(r['records_committed'] for r in audited),
                     'records_audited': sum(r['records_audited'] for r in audited),
                     'fully_audited_nodes': sum(1 for r in audited if r['audit_coverage'] == 'full'),
                     'sampled_nodes': sum(1 for r in audited if r['audit_coverage'] == 'sampled')},
        'nodes_with_missing_checkpoint': [{'run': r['run'], 'node': r['node'],
                                           'checkpoint': r['checkpoint_pin']['recorded_path']}
                                          for r in broken_pin],
        'checkpoint_hash_mismatches': [{'run': r['run'], 'node': r['node'],
                                        'matches_recorded': r['checkpoint_pin'].get('matches_recorded'),
                                        'recomputed_hash': r['checkpoint_pin'].get('recomputed_hash')}
                                       for r in hash_bad],
        'checkpoint_hashing_performed': hash_checkpoints,
        'timing_note': ('batched records share one wall_s across the slots of a batch, so summing record '
                        'wall_s multiplies the true node time by roughly the batch size; per-episode '
                        'latency must come from latency_ms_p50, never from wall_s'),
    }


def narrative(results: list[dict], payload: dict) -> str:
    lines = ['# PF-3: contract audit of the paths added after N1', '']
    lines.append(f'Generated {payload["generated"]} by `scripts/pf3_contract.py`. '
                 f'{payload["nodes_audited"]} nodes, '
                 f'{payload["coverage"]["records_audited"]} of '
                 f'{payload["coverage"]["records_committed"]} committed episodes recomputed from their '
                 f'own trace arrays ({payload["coverage"]["fully_audited_nodes"]} nodes fully, '
                 f'{payload["coverage"]["sampled_nodes"]} sampled). Read-only; nothing in this run '
                 'touched the GPU, the lock or a run directory.')
    lines.append('')
    lines.append('## Why this package exists')
    lines.append('')
    lines.append('The N1 audit reviewed the ACT student learning and evaluation contract. It predates the '
                  'Diffusion learner and the batched evaluator, and it never claimed to cover the expert '
                  'collector or the physics. Frame-key agreement is not proof of every semantic property, so '
                  'the later paths get their own check.')
    lines.append('')
    lines.append('## What was recomputed, and the outcome')
    lines.append('')
    predicate_result = ('FAILURES, listed below' if payload['nodes_with_array_or_predicate_disagreement']
                        else 'all audited records agree with their own arrays')
    batch_result = ('FAILURES' if payload['nodes_whose_recorded_batch_field_is_not_constant']
                    else 'the recorded batch_size field holds one value per audited node')
    missing = [item['node'] for item in payload['nodes_with_missing_checkpoint']]
    pin_result = 'missing: ' + ', '.join(missing) if missing else 'present in every audited node'
    if not payload['checkpoint_hashing_performed']:
        hash_result = 'not performed (pass --hash-checkpoints)'
    elif payload['checkpoint_hash_mismatches']:
        hash_result = 'MISMATCH: ' + ', '.join(item['node'] for item in payload['checkpoint_hash_mismatches'])
    else:
        hash_result = 'recomputed hashes match the recorded ones'
    label_result = (f'{len(payload["nodes_with_label_conflict"])} conflict(s), listed below')
    lines.append('| check | what it proves | result |')
    lines.append('|---|---|---|')
    lines.append(f'| geometry | `dxy` equals the norm of block minus target, and `yaw_error_deg` equals the '
                 f'registered wrapped difference | {predicate_result} |')
    lines.append('| predicate | initial / success / valid / timeout re-derived from the arrays | '
                 'same column as geometry: every flag is recomputed, not trusted |')
    lines.append('| episode end | a success ends the rollout on the step that satisfied the predicate | '
                 'included in the predicate count |')
    lines.append(f'| constant batch | every slot of a node runs at one batch size | {batch_result} |')
    lines.append(f'| checkpoint pin | the checkpoint each gate names is still on disk | {pin_result} |')
    lines.append(f'| checkpoint hash | the weights still hash to the recorded value | {hash_result} |')
    lines.append(f'| labels | policy, variant, terminal scope and evaluator agree | {label_result} |')
    lines.append('')
    if payload['nodes_with_label_conflict']:
        lines.append('### Label conflicts found')
        lines.append('')
        for item in payload['nodes_with_label_conflict']:
            lines.append(f'- `{item["run"]}/{item["node"]}`: terminal scope says `{item["terminal_scope"]}` '
                         f'while the committed records are `{item["record_variants"]}` and the config policy '
                         f'is `{item["config_policy"]}`. Classify by policy and variant. The terminal is left '
                         f'as written because rewriting a historical receipt is not a correction.')
        lines.append('')
    lines.append('### Timing boundary')
    lines.append('')
    lines.append('- ' + payload['timing_note'])
    for item in results:
        if item['records_audited'] and item['distinct_batched_wall_s']:
            ratio = (item['sum_of_record_wall_s'] / item['node_wall_s_from_elapsed']
                     if item['node_wall_s_from_elapsed'] else None)
            lines.append(f'- `{item["run"]}/{item["node"]}`: sum of record `wall_s` is '
                         f'{item["sum_of_record_wall_s"]} s against a node elapsed of '
                         f'{item["node_wall_s_from_elapsed"]} s'
                         + (f' (factor {ratio:.2f}, i.e. the batch width)' if ratio else ''))
    lines.append('')
    lines.append('## What this audit does not cover')
    lines.append('')
    lines.append('- Physics fidelity and expert-data quality. Re-deriving a predicate from stored arrays shows '
                  'the recorder and the arithmetic agree. It cannot show the simulator matches reality, and it '
                  'cannot show the stored truth arrays were sampled correctly.')
    lines.append('- Batched-versus-serial distributional equivalence. `reports/n6c_equivalence_20260918` '
                  'compared three short episodes and found no bitwise identity, with divergence from step 1 at '
                  'batch 3, against a reference that was allowed 1000 steps while the rehearsal had 60. That '
                  'is a bounded check, and a `PASS` gate on a batched node means the registered inventory is '
                  'complete and self-consistent, not equivalent to the serial path.')
    lines.append('- Training-time data selection, augmentation or loss semantics.')
    lines.append('- The inference noise stream. The seeding rule is documented and PF-2 states what '
                  'follows for matched batch groups, but neither correspondence nor difference has been '
                  'replayed here; that needs GPU work this package does not perform.')
    lines.append('')
    lines.append('## Verdict')
    lines.append('')
    blocking = (payload['nodes_with_array_or_predicate_disagreement']
                or payload['nodes_whose_recorded_batch_field_is_not_constant']
                or payload['nodes_with_missing_checkpoint'] or payload['checkpoint_hash_mismatches'])
    lines.append(('- ' + ('One or more recorded outcomes do not follow from their own traces, or a registered '
                          'asset is gone. Stop before quoting any number from the affected node and repair the '
                          'recorder, not the record.')
                  if blocking else
                  '- Every audited recorded outcome follows from its own trace arrays, the recorded '
                  'batch field holds one value per node, and every checkpoint named by a gate is still on '
                  'disk. A constant recorded `batch_size` shows what the recorder wrote down; it is not '
                  'proof that the policy internal queues stayed isolated or that the sampler behaved '
                  'correctly, which would need a replay. Where coverage is sampled the statement covers '
                  'the audited records only. The remaining limitations above still apply.'))
    return '\n'.join(lines) + '\n'


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description='PF-3 later-path contract audit')
    parser.add_argument('--out', default=None, help='override the stage directory (rehearsal)')
    parser.add_argument('--package', default=None, help='final package root')
    parser.add_argument('--runs', default=','.join(DEFAULT_RUNS))
    parser.add_argument('--limit', type=int, default=0, help='audit at most N episodes per node')
    parser.add_argument('--hash-checkpoints', action='store_true')
    parser.add_argument('--overwrite', action='store_true')
    args = parser.parse_args(argv)

    wanted = {r.strip() for r in args.runs.split(',') if r.strip()}
    runs = [e for e in ev.load_runs() if e['run'] in wanted]
    if not runs:
        raise SystemExit(f'none of {sorted(wanted)} has a manifest under runs/')
    results = []
    for entry in runs:
        for node in ev.run_nodes(entry)[0]:
            if node.get('kind') == 'eval':
                results.append(audit_node(entry, node, args.limit, args.hash_checkpoints))
    payload = summarise(results, args.hash_checkpoints)

    out = ev.stage_directory('pf3', args.out, args.package)
    ev.prepare_out_dir(out, args.overwrite, stage='pf3')
    ev.write_json(out / 'LATER_PATH_CONTRACT_AUDIT.json', {'summary': payload, 'nodes': results})
    (out / 'LATER_PATH_CONTRACT_AUDIT.md').write_text(narrative(results, payload), encoding='utf-8')
    if not args.out:
        ev.write_index(ev.package_root(args.package))

    print(f'PF-3 audit: {payload["nodes_audited"]} nodes, {payload["records_audited"]} of '
          f'{payload["coverage"]["records_committed"]} committed episodes recomputed')
    print(f'  predicate/geometry disagreements: {len(payload["nodes_with_array_or_predicate_disagreement"])} '
          f'node(s)')
    print(f'  nodes whose recorded batch field is not constant: '
          f'{len(payload["nodes_whose_recorded_batch_field_is_not_constant"])}')
    print(f'  missing checkpoints: {len(payload["nodes_with_missing_checkpoint"])}')
    print(f'  label conflicts: {len(payload["nodes_with_label_conflict"])}')
    print(f'  written to {out}')
    return 1 if payload['nodes_with_array_or_predicate_disagreement'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
