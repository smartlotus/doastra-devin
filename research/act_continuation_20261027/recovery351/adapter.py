"""Explicit-scope preload and351 scheduling, compatible with original evaluate."""
import copy
import math
import time
import uuid
from pathlib import Path
from research.pusht_formal_eval_20261024.ledger import Ledger, digest, read, durable_new
from research.pusht_formal_eval_20261024.design import matrix
from .evidence import Evidence, UNKNOWN, ELIGIBLE, require, checked


def validate_scope(scope, evidence):
    evidence.unchanged()
    require(scope.get('status') == 'FROZEN_RECOVERY351' and
            isinstance(scope.get('cpu_only'), bool), 'Explicit frozen scope required')
    require(scope.get('inheritance') == evidence.ref and scope.get('original_contract_sha256') ==
            digest(evidence.value['contract']) and scope.get('original_decision_sha256') ==
            digest(evidence.value['decision']), 'Original evidence/contract/decision binding')
    require(scope.get('unknown') == UNKNOWN and scope.get('eligible') == ELIGIBLE and
            scope.get('denominator') == 384, 'Frozen351 partition differs')
    require(isinstance(scope.get('authorization_ref'), str) and bool(scope['authorization_ref']),
            'Explicit authority reference; adapter does not grant authority')
    identity = scope.get('continuation_id', '')
    require(identity.startswith('act384-suffix-') and identity.replace('-', '').isalnum(),
            'Explicit portable successor identity')
    require(scope.get('historical_costs') == evidence.value['historical_costs'], 'Historical costs preserved')
    q = scope.get('qualification', {})
    require(q.get('policy') == 'NEW_DEPLOYMENT_FOUR_QUERY_ORIGINAL_FIXTURE' and
            q.get('already_spent_queries') == 12 and q.get('new_query_cap') == 4 and
            q.get('native_fixture_seconds') == 180, 'Explicit new4 qualification budget; preserve old12')
    budget = scope.get('budget', {})
    for key in ('wall_seconds', 'controls', 'physics_steps', 'neural_queries'):
        value = budget.get(key)
        require(type(value) in (int, float) and math.isfinite(value) and value > 0,
                'Explicit finite budget: ' + key)
    require(type(budget['controls']) is int and budget['controls'] <= 351000 and
            type(budget['physics_steps']) is int and budget['physics_steps'] <= 17550000 and
            type(budget['neural_queries']) is int and budget['neural_queries'] <= 58617,
            'Scientific ceilings cannot exceed original351 case caps')
    require(scope.get('old_run_reopened') is False and scope.get('confirmatory_statistics_allowed') is False,
            'Closed predecessor and incomplete384 preserved')
    return digest(scope)


class RecoveryLedger(Ledger):
    """Execution units351; summary384. Inherited evidence never becomes a local COMMIT."""
    def __init__(self, folder, contract, *, scope, evidence, runtime=None):
        self.scope = copy.deepcopy(scope)
        self.evidence = evidence
        self.scope_sha = validate_scope(self.scope, evidence)
        if not self.scope['cpu_only']:
            require(runtime is not None, 'Runtime admission parameters required before ledger writes')
            admission(evidence.root, self.scope, evidence, **runtime)
        require(contract == evidence.value['contract'], 'Exact original scientific contract')
        self.inherited = {r['unit']: copy.deepcopy(r) for r in evidence.value['inherited']}
        self.all_units = {u['id']: u for u in matrix()}
        super().__init__(folder, contract)
        # Original evaluate reads COMMIT only for its execution units. Keep historical
        # content in a separate view, never materialize counterfeit COMMITs.
        self.units = {u['id']: u for u in matrix()[33:]}
        self.continuation_id = self.scope['continuation_id']
        path = self.folder / 'RECOVERY351.json'
        record = dict(scope_sha256=self.scope_sha, inheritance_sha256=evidence.ref['sha256'])
        if path.exists():
            require(read(path) == record, 'Recovery run binding changed')
        else:
            durable_new(path, record)
        for unit in list(self.inherited) + UNKNOWN:
            require(not (self.folder / 'episodes' / digest(unit)).exists(), 'Historical journals must not be fabricated')

    def state(self, unit):
        require(unit in self.all_units, 'Unregistered384 identity')
        if unit in self.inherited or unit in UNKNOWN:
            require(not (self.folder / 'episodes' / digest(unit)).exists(), 'Historical journals must not be fabricated')
            return self.inherited[unit]['outcome'] if unit in self.inherited else 'UNKNOWN_OPEN_NO_REPLAY'
        return super().state(unit)

    def inherited_rows(self):
        return copy.deepcopy(list(self.inherited.values()))

    def summary(self):
        rows = [dict(unit, status=self.state(key)) for key, unit in self.all_units.items()]
        return dict(contract_sha256=self.identity, scope_sha256=self.scope_sha,
                    denominator=384, independent_roots=48, rows=rows,
                    counts={s: sum(r['status'] == s for r in rows) for s in
                            ('SUCCESS','FAILURE','INVALID_INITIAL','UNKNOWN_OPEN_NO_REPLAY','NOT_RUN')},
                    historical_unknown=list(UNKNOWN), inherited_measured_contents=31,
                    inherited_original_commits=7, inherited_recovered_measurements=24,
                    confirmatory_statistics_allowed=False, continuation_id=self.continuation_id,
                    historical_costs=copy.deepcopy(self.scope['historical_costs']))

    def next_unit(self):
        rows = [(key, self.state(key)) for key in self.units]
        require(not any(state == 'UNKNOWN_OPEN_NO_REPLAY' for _, state in rows),
                'New UNKNOWN blocks all further work; no replay/skip')
        if (self.folder / 'STOP').exists() or (self.folder.parent / 'STOP').exists():
            return None
        return next((self.units[key] for key, state in rows if state == 'NOT_RUN'), None)

    def open(self, unit):
        require(validate_scope(self.scope, self.evidence) == self.scope_sha, 'Frozen scope changed in memory')
        require(unit in self.units, 'Inherited UNKNOWN or measurement cannot replay')
        expected = self.next_unit()
        require(expected is not None and expected['id'] == unit, 'STOP or exact next351 identity required')
        spent = dict(controls=0, physics_steps=0, neural_queries=0)
        for key in self.units:
            if self.state(key) in ('SUCCESS','FAILURE','INVALID_INITIAL'):
                counts = read(self.directory(key) / 'COMMIT.json')['row']['counters']
                for name, counter in (('controls','control_entered'), ('physics_steps','physics_reserved'),
                                      ('neural_queries','query_entered')):
                    spent[name] += counts.get(counter, 0)
        # Reserve a complete original case before OPEN. A smaller residual budget
        # cannot start a case then silently truncate its scientific horizon.
        for name, reservation in (('controls',1000), ('physics_steps',50000), ('neural_queries',167)):
            require(spent[name] + reservation <= self.scope['budget'][name], 'Remaining whole-case budget: ' + name)
        if not self.scope['cpu_only']:
            start = self.scope.get('started_wall')
            require(type(start) in (int,float) and math.isfinite(start) and
                    start <= time.time() < start + self.scope['budget']['wall_seconds'], 'Actual wall deadline')
        return super().open(unit)

    def commit(self, unit, *args, **kwargs):
        require(unit in self.units, 'Cannot fabricate inherited COMMIT')
        return super().commit(unit, *args, **kwargs)


def preload(root, scope, target, *, runtime=None):
    """CPU-only full-byte evidence preload. No models, qualification or provider I/O."""
    evidence = Evidence(root, scope['inheritance'])
    frozen = copy.deepcopy(scope)
    identity = validate_scope(frozen, evidence)
    target = Path(target).resolve()
    target.relative_to(Path(root).resolve())
    def factory(folder, actual_contract):
        require(Path(folder).resolve() == target and digest(frozen) == identity, 'Exact owned evaluation target')
        evidence.unchanged()
        return RecoveryLedger(folder, actual_contract, scope=frozen, evidence=evidence, runtime=runtime)
    ledger = factory(target, evidence.value['contract'])
    ledger.next_unit()  # unresolved new OPEN rejected before model construction
    return ledger, factory


def validate_closure(closure, inheritance_sha256):
    """Accept a bounded known-lineage reconciliation, never global nonuse proof."""
    require(closure.get('status') == 'ROOT_ACCEPTED_ACT004_CLOSED_EXPOSURE_BOUNDARY' and
            closure.get('claim_scope') == 'ACT004_INSPECTED_SOURCE_AND_SURVIVING_OBJECT_LINEAGE' and
            closure.get('inheritance_sha256') == inheritance_sha256 and
            all(closure.get(k) is True for k in ('original_writer_closed',
                'no_other_known_writer_in_inspected_lineage',
                'no_known_unreconciled_deletion_in_inspected_lineage', 'sequential_source_bound')),
            'Explicit scoped Root closure/exposure reconciliation required')


def admission(root, scope, evidence, *, deployment_identity, actual_notebook_uuid,
              boot_file='/proc/sys/kernel/random/boot_id', now=None):
    """Validate Root's final binding, never fills absent closure/budget/source fields."""
    identity = validate_scope(scope, evidence)
    require(scope['cpu_only'] is False, 'CPU fixture cannot admit runtime')
    actual = dict(notebook_uuid=actual_notebook_uuid, boot_id=Path(boot_file).read_text().strip())
    require(set(deployment_identity) == {'notebook_uuid','boot_id'} and deployment_identity == actual,
            'Actual notebook/boot binding required')
    for value in actual.values():
        require(str(uuid.UUID(value)) == value, 'Canonical actual deployment UUID')
    require(scope.get('deployment_identity') == actual, 'Scope actual deployment differs')
    source = scope.get('source', [])
    names = {r['path'] for r in source}
    required = {'research/act_continuation_20261027/recovery351/'+n for n in
                ('adapter.py','evidence.py')}
    required |= {'research/act_eval_suffix_20261024/'+n for n in ('evaluate.py','worker.py')}
    required |= {'research/pusht_formal_eval_20261024/'+n for n in
                 ('ledger.py','design.py','persistence.py','qualify.py')}
    required |= {'research/act_time_20261021/'+n for n in ('serving.py','formal_native.py')}
    require(required <= names and len(names) == len(source), 'Explicit runtime source closure required')
    for ref in source:
        checked(root, ref)
    closure = read(checked(root, scope['closure']))
    validate_closure(closure, evidence.ref['sha256'])
    clock = time.time() if now is None else now
    start = scope.get('started_wall')
    require(type(start) in (int,float) and math.isfinite(start) and
            start <= clock < start + scope['budget']['wall_seconds'], 'Finite actual wall interval')
    return dict(scope_sha256=identity, deployment_identity=actual,
                deadline=start + scope['budget']['wall_seconds'], new_qualification_query_cap=4)


def validate_qualification_identity(scope, contract, decision, deployment_identity, receipt):
    """Pure check useful to callers before the original full-file reuse validator."""
    require(deployment_identity == scope.get('deployment_identity'), 'Qualification actual boot differs')
    generation = 'eval384-qualification-' + digest([contract, decision,
                  scope['continuation_id'], deployment_identity])
    require(receipt.get('deployment_identity') == deployment_identity and
            receipt.get('contract_sha256') == digest(contract) and
            receipt.get('decision_sha256') == digest(decision) and
            receipt.get('provider', {}).get('generation') == generation,
            'Qualification receipt is bound to exact new scope/deployment')
    return generation
