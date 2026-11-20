"""Bounded historical-metadata exposure preparation; never materializes roots.

Only the explicit allowlist below is opened. References inside a document are
recorded, never followed. Seed disjointness is not physical-root independence.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re


CONTRACTS = tuple(f'plans/{name}/CONTRACT.json' for name in (
    '20261010_feedback_cycle', '20261010_execution_split',
    '20261010_ensemble_split', '20261011_pool_confirmation'))
SPLITS = ('runs/fte_bridge_20261007/FTE_SPLIT.json',
          'runs/fte_bridge_seed6102_20261008/FTE_SPLIT.json')
ACT = 'reports/act_continuation_20261027/EXPOSURE.json'
N33 = 'reports/recovery_learning_20261012/N33_RESULT_REPORT.md'
B_FREEZE = '.runtime/ab_b_local_20261110/graph_mesa_qualification_001/FREEZE.json'
B_CLOSE = '.runtime/ops_ab_b_b02a/reports/ab_b/B02a/GRAPH_FINAL_CLOSEOUT.json'
B_CONTRACTS = ('.runtime/ab_b_local_20261110/b02a/CONTRACT_FROZEN.json',
               '.runtime/ab_b_local_20261110/b02a_graph/CONTRACT_FROZEN.json')
ACT_OUTPUT = 'plans/pusht_formal_act_20261022/OUTPUT_CONTRACT.json'
PROPOSED = (2026111101, 2026111124)
HASH = re.compile(r'[a-f0-9]{64}')
KNOWN_SCHEMAS = {'fresh-feedback-diagnostic-v1', 'execution-split-v1',
                 'ensemble-split-v1', 'pool-confirmation-v1', 'fte-teacher-only-split-v1'}
# Snapshot the 27 authorized historical metadata paths. A newly appearing
# confirmation directory must not silently become an input to this audit.
MATERIALIZED = tuple('runs/'+name+'/RESETS_MATERIALIZED.json' for name in (
    'ensemble_split_20261010', 'f4_learning_20261010/evaluation', 'feedback_cycle_20261010',
    'fte_bridge_20261007_dev', 'fte_bridge_20261007_dev_r2', 'fte_bridge_20261008_dev',
    'fte_bridge_seed6102_20261008_dev', 'fte_correction_20261008_dev',
    'fte_recovery_validation_20261008/confirmation', 'fte_recovery_validation_20261008/screen',
    'fte_recovery_validation_rehearsal_20261008/screen', 'g03_peval_v2_92059f43fbd0',
    'g04_fewstep_0ac82c69f90a', 'g04_fewstep_1d6736e98973', 'g04_fewstep_9efc1be07c05',
    'g05r_eval_f7c517d1e0ae', 'g05_eval_65eab85e9e4a', 'g05_eval_d0c15909e3b9',
    'g1_noise_removal_20261013/states', 'g2_mechanism_20261009/seed_6101',
    'g2_mechanism_20261009/seed_6102', 'local_policy_edit_fresh_20261013/states',
    'pool_confirmation_20261011', 'rbc_dev_h1te_5000_20261006', 'rbc_dev_h1_5000_20261006',
    'rbc_dev_h6_5000_20261006', 'rbc_dev_h6_pilot_20261006'))


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return digest(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def overlaps(first, second):
    """Inclusive interval comparison without expanding either range."""
    if any(type(x) is not int for x in (*first, *second)) or first[0] > first[1] or second[0] > second[1]:
        raise ValueError('Expected ordered integer intervals')
    return max(first[0], second[0]) <= min(first[1], second[1])


def allowed_sources(root):
    rows = [(path, 'materialized') for path in MATERIALIZED]
    rows += [(path, 'contract') for path in CONTRACTS]
    rows += [(path, 'split') for path in SPLITS]
    return sorted(set(rows))+[(ACT, 'act'), (ACT_OUTPUT, 'act_output'), (N33, 'n33'),
        (B_FREEZE, 'b_freeze'), (B_CLOSE, 'b_close')]+[(path, 'b_contract') for path in B_CONTRACTS]


class Registry:
    def __init__(self):
        self.ranges, self.hashes, self.ancestors, self.unresolved = [], [], [], []

    def issue(self, source, field, reason):
        self.unresolved.append(dict(source=source, field=field, reason=reason, status='UNRESOLVED'))

    def seed(self, low, high, source, field, condition, semantics):
        if type(low) is not int or type(high) is not int or low < 0 or low > high:
            self.issue(source, field, 'Unsupported seed/range representation')
            return
        self.ranges.append(dict(low=low, high=high, source=source, field=field,
                                condition=condition, semantics=semantics,
                                scope='Seed exclusion only; task and physical identity not inferred'))

    def scan(self, value, source, field='$', condition=None, semantics='DECLARED_EXPOSED_OR_RESERVED'):
        if isinstance(value, list):
            for item in value:
                self.scan(item, source, field+'[*]', condition, semantics)
            return
        if not isinstance(value, dict):
            return
        condition = value.get('condition', condition)
        if not isinstance(condition, (str, type(None))):
            condition = None
        for key, item in value.items():
            path = field+'.'+key
            if key in ('inputs', 'claims', 'caps_hours', 'planned_seeds', 'query_seed', 'policy_seed',
                       'training_seed', 'train_seeds', 'optimization_seed', 'fte_seed'):
                continue
            category = semantics
            if key in ('potential_units', 'search_only_objects'):
                category = 'DECLARED_POTENTIAL_EXCLUDED_NOT_PROVEN_EXECUTED'
            if key == 'substituted':
                category = 'EXPOSED_SUBSTITUTED_CANDIDATE'
            if key in ('train', 'validation') and source.endswith('FTE_SPLIT.json'):
                category = 'EXPOSED_FTE_'+key.upper()
            if key in ('seed_window', 'reset_seed_window'):
                if isinstance(item, list) and len(item) == 2:
                    self.seed(*item, source, path, condition, 'DECLARED_WINDOW_INCLUSIVE_EXCLUSION')
                else:
                    self.issue(source, path, 'Unknown seed-window representation')
                continue
            is_seed = ('seed' in key.lower() and not any(word in key.lower() for word in ('sha', 'rule', 'audit')))
            is_base = key.endswith('_base') or key in ('base', 'registered_base')
            if (is_seed or is_base or key in ('root', 'ancestor_seed')) and type(item) is int:
                self.seed(item, item, source, path, condition, category)
                # Preserve prospective probe windows conservatively, without
                # claiming every candidate was simulated or accepted.
                span = next((value.get(k) for k in ('max_probe', 'probe_span', 'span')
                             if type(value.get(k)) is int), None)
                prefix = key.removesuffix('_base')
                count = value.get(prefix+'_count') if key.endswith('_base') else value.get('count', value.get('states'))
                if is_base or 'base_seed' in key:
                    if span is not None and span > 0:
                        # Inclusive upper bound also excludes a possible
                        # max-offset interpretation of historical probe caps.
                        self.seed(item, item+span, source, path+'+probe_bound', condition,
                                  'DECLARED_PROBE_BOUND_CONSERVATIVE_NOT_ALL_EXECUTED')
                    elif type(count) is int and count > 0:
                        self.seed(item, item+count-1, source, path+'+count', condition,
                                  'DECLARED_COUNT_BOUND_NOT_PROVEN_EXECUTED')
            elif is_seed and isinstance(item, list) and all(type(seed) is int for seed in item):
                for seed in item:
                    self.seed(seed, seed, source, path, condition, category)
            elif is_seed and not isinstance(item, (dict, list, str, bool)) and item is not None:
                self.issue(source, path, 'Seed-like field has unresolved semantics')
            if key in ('initial_state_sha256', 'physical_root_sha256', 'reset_sha256'):
                if isinstance(item, str) and HASH.fullmatch(item):
                    self.hashes.append(dict(sha256=item, source=source, field=path,
                        namespace='DECLARED_'+key.upper()+'_UNVERIFIED_ENCODING',
                        condition=condition, seed=value.get('seed', value.get('reset_seed'))))
                else:
                    self.issue(source, path, 'Malformed declared physical identity')
            if 'ancestor' in key.lower() or key in ('parent_root', 'parent_reset'):
                self.ancestors.append(dict(source=source, field=path, declared_value=item))
                self.issue(source, path, 'Ancestor identity is declared only; no external references opened')
            self.scan(item, source, path, condition, category)

    def compact(self):
        grouped = {}
        for row in self.ranges:
            key = tuple((name, row[name]) for name in row if name not in ('low', 'high'))
            grouped.setdefault(key, []).append((row['low'], row['high']))
        result = []
        for key, intervals in grouped.items():
            merged = []
            for low, high in sorted(set(intervals)):
                if merged and low <= merged[-1][1]+1:
                    merged[-1] = (merged[-1][0], max(high, merged[-1][1]))
                else:
                    merged.append((low, high))
            result += [dict(key, low=low, high=high) for low, high in merged]
        self.ranges = sorted(result, key=lambda row: (row['low'], row['high'], row['source'], row['field']))
        self.hashes = list({canonical(row): row for row in self.hashes}.values())
        self.unresolved = list({canonical(row): row for row in self.unresolved}.values())

    def conflicts(self, low, high):
        return [row for row in self.ranges if overlaps((low, high), (row['low'], row['high']))]


def parse_document(registry, data, source, kind):
    if kind == 'n33':
        for seed in (20300014, 20300005, 20292018):
            if str(seed) not in data:
                registry.issue(source, '$', f'Known N33 ancestor {seed} absent from pinned report')
            else:
                registry.seed(seed, seed, source, 'known_N33_ancestor', 'home', 'EXPOSED_RECOVERY_ANCESTOR')
        return
    if not isinstance(data, dict):
        registry.issue(source, '$', 'Unknown top-level schema')
        registry.scan(data, source)
        return
    if kind in ('contract', 'split') and data.get('schema') not in KNOWN_SCHEMAS:
        registry.issue(source, '$.schema', 'Unrecognized contract/split schema')
    if kind == 'materialized' and not ('count' in data and ('resets' in data or 'seed_window' in data)):
        registry.issue(source, '$', 'Unrecognized materialized-reset schema')
    if kind == 'b_freeze':
        forbidden = data.get('spec', {}).get('forbidden_reset_sha256')
        if not isinstance(forbidden, list) or len(forbidden) != 100 or not all(
                isinstance(item, str) and HASH.fullmatch(item) for item in forbidden):
            registry.issue(source, '$.spec.forbidden_reset_sha256', 'Expected original 100 P1 raw reset NPZ digests')
        else:
            registry.hashes += [dict(sha256=item, namespace='P1_ORIGINAL_RESET_NPZ_SHA256',
                                     source=source, field='$.spec.forbidden_reset_sha256',
                                     condition=None, seed=None) for item in forbidden]
        # Do not reinterpret arbitrary archive or model hashes as root hashes.
    if kind == 'act_output':
        roots = data.get('experiment', {}).get('evaluation_root_ids')
        if roots != list(range(2036103200, 2036103248)):
            registry.issue(source, '$.experiment.evaluation_root_ids', 'Current ACT finite cohort differs')
        else:
            registry.seed(roots[0], roots[-1], source, '$.experiment.evaluation_root_ids', None,
                          'ENTIRE_ACT_FINITE_COHORT_EXCLUDED_INCLUDING_UNKNOWNS')
    if kind == 'b_contract':
        roots = data.get('roots', [])
        if len(roots) != 24 or any(type(row.get('reset_seed')) is not int for row in roots):
            registry.issue(source, '$.roots', 'B02a frozen root cohort could not be resolved')
    if kind == 'act':
        for item in data.get('historical_unknown', []):
            match = re.fullmatch(r'(\d+)/([^/]+)/[^/]+', item) if isinstance(item, str) else None
            if match:
                seed = int(match[1])
                registry.seed(seed, seed, source, '$.historical_unknown', match[2], 'UNKNOWN_OPEN_EXCLUDED_NO_REPLAY')
    registry.scan(data, source)


def audit(root, sources=None):
    root = Path(root).resolve()
    registry, pins = Registry(), []
    sources = allowed_sources(root) if sources is None else sources
    for relative, kind in sources:
        path = (root / relative).resolve()
        try:
            path.relative_to(root)
        except ValueError:
            raise ValueError('Metadata source escaped the explicit project root') from None
        if not path.is_file():
            pins.append(dict(path=relative, kind=kind, status='MISSING'))
            registry.issue(relative, '$', 'Allowed metadata source missing')
            continue
        raw = path.read_bytes()
        pin = dict(path=relative, kind=kind, bytes=len(raw), sha256=digest(raw), status='BYTES_PINNED')
        pins.append(pin)
        try:
            data = raw.decode('utf-8-sig') if kind == 'n33' else json.loads(raw)
            parse_document(registry, data, relative, kind)
        except (ValueError, TypeError, KeyError) as error:
            pin['status'] = 'PARSE_UNRESOLVED'
            registry.issue(relative, '$', str(error)[:300])
    registry.compact()
    conflicts = registry.conflicts(*PROPOSED)
    registry.issue('coverage', '$', 'Candidate physical root hashes must be materialized in cloud and checked in the original NPZ namespace')
    hash_groups = {}
    for row in registry.hashes:
        group = tuple((key, row[key]) for key in ('source', 'namespace', 'condition'))
        hash_groups.setdefault(group, set()).add(row['sha256'])
    compact_hashes = [dict(group, sha256=sorted(values)) for group, values in hash_groups.items()]
    registry_value = dict(seed_ranges=registry.ranges, physical_hashes=compact_hashes,
                          ancestor_references=registry.ancestors)
    return dict(schema='ab-a-exposure-preparation-v1', status='PROPOSED_NOT_MATERIALIZED',
        observed_utc=datetime.now(timezone.utc).isoformat(), source_pins=pins,
        source_pins_sha256=canonical(pins), registry=registry_value,
        registry_sha256=canonical(registry_value),
        proposed=dict(condition='home', seed_range_inclusive=list(PROPOSED), count=24,
                      status='PROPOSED_NOT_MATERIALIZED', metadata_seed_conflicts=conflicts,
                      metadata_seed_disjoint=not conflicts, physical_root_sha256=None,
                      root_binding_status='PENDING_SAME_NAMESPACE_CLOUD_CHECK',
                      split_assignment=None, frozen=False),
        coverage=dict(status='INCOMPLETE', materialized_metadata_files=sum(kind == 'materialized' for _, kind in sources),
                      complete=False, unresolved=registry.unresolved,
                      no_new_confirmation_files_opened=True, followed_metadata_references=False,
                      claim='Only explicit bounded historical metadata; no independent-freshness acceptance'),
        scientific_calls=0, optimizer_updates=0, a03_open=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project-root', required=True)
    parser.add_argument('--output')
    args = parser.parse_args(argv)
    result = audit(args.project_root)
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n', encoding='utf8')
    print(json.dumps(dict(status=result['status'], source_pins=len(result['source_pins']),
                         seed_ranges=len(result['registry']['seed_ranges']),
                         physical_hashes=len(result['registry']['physical_hashes']),
                         proposal_metadata_conflicts=len(result['proposed']['metadata_seed_conflicts']),
                         coverage=result['coverage']['status'])))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
